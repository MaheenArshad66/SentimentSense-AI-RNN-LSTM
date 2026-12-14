const assert = require("node:assert");
const { predict } = require("../api/_inference");

for (const model of ["simple_rnn", "lstm"]) {
  const result = predict(model, "I loved this movie, it was fantastic and wonderful.");
  assert.ok(["negative", "neutral", "positive"].includes(result.label));
  const total = Object.values(result.probabilities).reduce((sum, value) => sum + value, 0);
  assert.ok(Math.abs(total - 1) < 0.00001, `${model} probabilities must sum to 1`);
  console.log(model, result);
}
console.log("Web inference smoke test passed.");
