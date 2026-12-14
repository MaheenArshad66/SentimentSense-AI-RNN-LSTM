module.exports = function handler(req, res) {
  if (req.method !== "GET") {
    return res.status(405).json({ error: "Method not allowed. Use GET." });
  }
  return res.status(200).json({
    status: "ok",
    service: "SentimentSense AI inference API",
    models: ["simple_rnn", "lstm"],
  });
};
