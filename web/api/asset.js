const fs = require("fs");
const path = require("path");

const ALLOWED = new Set([
  "model_comparison",
  "simple_rnn_confusion_matrix",
  "lstm_confusion_matrix",
  "simple_rnn_accuracy_curves",
  "lstm_accuracy_curves",
  "simple_rnn_loss_curves",
  "lstm_loss_curves",
  "project_banner",
]);

module.exports = function handler(req, res) {
  const name = String((req.query && req.query.name) || "");
  if (!ALLOWED.has(name)) {
    return res.status(404).json({ error: "Asset not found." });
  }
  try {
    const encoded = fs.readFileSync(
      path.join(__dirname, "..", "assets", `${name}.png.b64`),
      "utf-8"
    );
    const image = Buffer.from(encoded, "base64");
    res.setHeader("Content-Type", "image/png");
    res.setHeader("Cache-Control", "public, max-age=86400");
    return res.status(200).send(image);
  } catch (error) {
    return res.status(500).json({ error: "Asset could not be loaded." });
  }
};
