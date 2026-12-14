const { predict } = require("./_inference");

module.exports = async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed. Use POST." });
  }
  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
    const text = typeof body.text === "string" ? body.text.trim() : "";
    const requestedModel = body.model || "both";
    if (!text || text.length > 1000) {
      return res.status(422).json({ error: "Text must contain 1 to 1000 characters." });
    }
    const modelNames =
      requestedModel === "both" ? ["simple_rnn", "lstm"] : [requestedModel];
    const started = Date.now();
    const predictions = {};
    for (const modelName of modelNames) {
      predictions[modelName] = predict(modelName, text);
    }
    return res.status(200).json({
      text,
      predictions,
      inference_ms: Date.now() - started,
      source: "trained Keras weights exported for serverless inference",
    });
  } catch (error) {
    return res.status(error.statusCode || 500).json({
      error: error.message || "Prediction failed.",
    });
  }
};
