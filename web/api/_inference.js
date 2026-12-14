// Real inference with the exact weights exported from the trained Keras models.
// TensorFlow is too large for this serverless function, so this file performs
// the same Embedding -> SimpleRNN/LSTM -> Dense(Softmax) forward pass in JS.
// scripts/verify_web_inference.py checks these probabilities against Keras.

const fs = require("fs");
const path = require("path");
const zlib = require("zlib");

const webRoot = path.join(__dirname, "..");
const compressedWeights = Buffer.concat(
  fs
    .readdirSync(webRoot)
    .filter((name) => name.startsWith("model_weights.part") && name.endsWith(".b64"))
    .sort()
    .map((name) => Buffer.from(fs.readFileSync(path.join(webRoot, name), "utf-8"), "base64"))
);
const weights = JSON.parse(zlib.gunzipSync(compressedWeights).toString("utf-8"));

const FILTER_CHARS = /[!"#$%&()*+,\-./:;<=>?@[\\\]^_`{|}~]/g;

function cleanText(text) {
  return String(text)
    .replace(/https?:\/\/\S+|www\.\S+/g, " ")
    .replace(/@\w+/g, " ")
    .replace(/#/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenize(text) {
  const cleaned = cleanText(text).toLowerCase().replace(FILTER_CHARS, " ");
  const tokens = cleaned.split(/\s+/).filter(Boolean);
  const ids = tokens
    .slice(-weights.max_sequence_length)
    .map((token) => weights.word_index[token] ?? weights.oov_index);
  // Match Keras pre-padding exactly, including the learned padding embedding.
  const padding = new Array(Math.max(0, weights.max_sequence_length - ids.length)).fill(0);
  return { sequence: [...padding, ...ids], tokenCount: ids.length };
}

function addMatVec(vector, matrix, output) {
  for (let row = 0; row < matrix.length; row += 1) {
    const value = vector[row];
    if (value === 0) continue;
    const weightsRow = matrix[row];
    for (let col = 0; col < weightsRow.length; col += 1) {
      output[col] += value * weightsRow[col];
    }
  }
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function runSimpleRnn(model, sequence) {
  const units = model.bias.length;
  let hidden = new Array(units).fill(0);
  for (const tokenId of sequence) {
    const next = [...model.bias];
    addMatVec(model.embedding[tokenId], model.kernel, next);
    addMatVec(hidden, model.recurrent_kernel, next);
    hidden = next.map((value) => Math.tanh(value));
  }
  return hidden;
}

function runLstm(model, sequence) {
  const units = model.bias.length / 4;
  let hidden = new Array(units).fill(0);
  let cell = new Array(units).fill(0);
  for (const tokenId of sequence) {
    const gates = [...model.bias];
    addMatVec(model.embedding[tokenId], model.kernel, gates);
    addMatVec(hidden, model.recurrent_kernel, gates);
    const nextCell = new Array(units);
    const nextHidden = new Array(units);
    for (let i = 0; i < units; i += 1) {
      // Keras LSTM gate order is input, forget, cell candidate, output.
      const inputGate = sigmoid(gates[i]);
      const forgetGate = sigmoid(gates[units + i]);
      const candidate = Math.tanh(gates[2 * units + i]);
      const outputGate = sigmoid(gates[3 * units + i]);
      nextCell[i] = forgetGate * cell[i] + inputGate * candidate;
      nextHidden[i] = outputGate * Math.tanh(nextCell[i]);
    }
    cell = nextCell;
    hidden = nextHidden;
  }
  return hidden;
}

function predict(modelName, text) {
  const { sequence, tokenCount } = tokenize(text);
  if (tokenCount === 0) {
    const error = new Error("Please enter at least one English word.");
    error.statusCode = 422;
    throw error;
  }
  const model = weights.models[modelName];
  if (!model) {
    const error = new Error(`Unknown model: ${modelName}`);
    error.statusCode = 400;
    throw error;
  }
  const hidden = modelName === "lstm" ? runLstm(model, sequence) : runSimpleRnn(model, sequence);
  const logits = [...model.dense_bias];
  addMatVec(hidden, model.dense_kernel, logits);
  const maxLogit = Math.max(...logits);
  const exponentials = logits.map((value) => Math.exp(value - maxLogit));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  const probabilities = exponentials.map((value) => value / total);
  const bestIndex = probabilities.indexOf(Math.max(...probabilities));
  return {
    model: modelName,
    label: weights.label_names[bestIndex],
    confidence_percent: Math.round(probabilities[bestIndex] * 10000) / 100,
    probabilities: Object.fromEntries(
      weights.label_names.map((label, index) => [label, Math.round(probabilities[index] * 1e6) / 1e6])
    ),
    tokens_used: tokenCount,
  };
}

module.exports = { predict, tokenize };
