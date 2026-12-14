const sentenceInput = document.querySelector("#sentence");
const message = document.querySelector("#message");
const apiStatus = document.querySelector("#api-status");
const buttons = [...document.querySelectorAll(".actions button")];

function setLoading(isLoading) {
  buttons.forEach((button) => { button.disabled = isLoading; });
}

function renderPrediction(modelName, prediction) {
  const card = document.querySelector(`#card-${modelName}`);
  const sentiment = card.querySelector(".sentiment");
  const confidence = card.querySelector(".confidence");
  const bars = card.querySelector(".bars");
  sentiment.textContent = prediction.label;
  sentiment.className = `sentiment ${prediction.label}`;
  confidence.textContent = `${prediction.confidence_percent.toFixed(2)}% confidence · ${prediction.tokens_used} tokens used`;
  bars.innerHTML = Object.entries(prediction.probabilities).map(([label, probability]) => `
    <div class="bar-row">
      <span>${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(probability * 100).toFixed(2)}%"></div></div>
      <strong>${(probability * 100).toFixed(1)}%</strong>
    </div>`).join("");
}

async function predict(model) {
  const text = sentenceInput.value.trim();
  if (!text) {
    message.textContent = "Please enter an English sentence first.";
    sentenceInput.focus();
    return;
  }
  setLoading(true);
  message.textContent = "Running trained model inference…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");
    Object.entries(data.predictions).forEach(([modelName, prediction]) => {
      renderPrediction(modelName, prediction);
    });
    message.textContent = `Prediction complete in ${data.inference_ms} ms using trained model weights.`;
  } catch (error) {
    message.textContent = error.message;
  } finally {
    setLoading(false);
  }
}

function resetAnalyzer() {
  sentenceInput.value = "";
  message.textContent = "";
  ["simple_rnn", "lstm"].forEach((modelName) => {
    const card = document.querySelector(`#card-${modelName}`);
    const sentiment = card.querySelector(".sentiment");
    sentiment.textContent = "Waiting for input";
    sentiment.className = "sentiment neutral";
    card.querySelector(".confidence").textContent = "Confidence will appear here.";
    card.querySelector(".bars").innerHTML = "";
  });
  sentenceInput.focus();
}

async function loadMetrics() {
  const body = document.querySelector("#metrics-body");
  try {
    const response = await fetch("assets/metrics.json");
    if (!response.ok) throw new Error("Metrics file unavailable");
    const results = await response.json();
    const rows = [
      ["Accuracy", "accuracy"],
      ["Macro precision", "macro_precision"],
      ["Macro recall", "macro_recall"],
      ["Macro F1-score", "macro_f1"],
      ["Weighted F1-score", "weighted_f1"],
      ["Test loss", null],
      ["Parameters", null],
      ["Epochs trained", null],
    ];
    body.innerHTML = rows.map(([label, key]) => {
      const value = (kind) => {
        if (key) return `${(results[kind].metrics[key] * 100).toFixed(2)}%`;
        if (label === "Test loss") return results[kind].test_loss.toFixed(4);
        if (label === "Parameters") return results[kind].parameters.toLocaleString();
        return results[kind].epochs_trained;
      };
      return `<tr><td>${label}</td><td>${value("simple_rnn")}</td><td>${value("lstm")}</td></tr>`;
    }).join("");
  } catch (error) {
    body.innerHTML = `<tr><td colspan="3">Measured metrics could not be loaded: ${error.message}</td></tr>`;
  }
}

async function checkApi() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("API unavailable");
    apiStatus.textContent = "● Inference API online";
    apiStatus.classList.add("ok");
  } catch {
    apiStatus.textContent = "○ Inference API unavailable";
  }
}

document.querySelector("#predict-both").addEventListener("click", () => predict("both"));
document.querySelector("#predict-rnn").addEventListener("click", () => predict("simple_rnn"));
document.querySelector("#predict-lstm").addEventListener("click", () => predict("lstm"));
document.querySelector("#reset").addEventListener("click", resetAnalyzer);
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    sentenceInput.value = button.dataset.example;
    predict("both");
  });
});

loadMetrics();
checkApi();
