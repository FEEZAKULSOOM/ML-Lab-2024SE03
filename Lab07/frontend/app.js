const form = document.getElementById("predictForm");
const predLakhEl = document.getElementById("predLakh");
const predPkrEl = document.getElementById("predPkr");
const outSummaryEl = document.getElementById("outSummary");
const submitBtn = document.getElementById("submitBtn");

async function runPrediction(e) {
  if (e) e.preventDefault();

  submitBtn.textContent = "Calculating...";
  submitBtn.disabled = true;

  try {
    const payload = {
      model_name: document.getElementById("model_name").value,
      year: Number(document.getElementById("year").value),
      kms_driven: Number(document.getElementById("kms_driven").value),
      fuel: document.getElementById("fuel").value,
    };

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error("Prediction request failed");
    const data = await res.json();

    predLakhEl.textContent = `${data.predicted_price_lakh.toFixed(2)} lakh`;
    predPkrEl.textContent = `PKR ${data.estimated_pkr.toLocaleString("en-US")}`;
    outSummaryEl.textContent = `${payload.year} ${payload.model_name} · ${payload.kms_driven.toLocaleString("en-US")} km · ${payload.fuel}`;
  } catch (error) {
    console.error(error);
    predLakhEl.textContent = "Error";
    predPkrEl.textContent = "Check server connection";
  } finally {
    submitBtn.textContent = "Calculate Estimate";
    submitBtn.disabled = false;
  }
}

form.addEventListener("submit", runPrediction);
runPrediction(null);