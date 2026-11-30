// Dashboard logic: talks to the JSON API of the serving container.

const form = document.getElementById("predict-form");
const inputs = Array.from(form.querySelectorAll("input"));
const history = [];
let loadedSample = null; // the test wine currently in the form, if any

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showList(id, items) {
  const list = document.getElementById(id);
  list.replaceChildren(...items.map((t) => el("li", t)));
  list.hidden = items.length === 0;
}

function pct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

// ---------- model card ----------
async function loadModelInfo() {
  const pill = document.getElementById("status-pill");
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) throw new Error(`status ${res.status}`);
    const m = await res.json();
    pill.textContent = `Serving: ${m.model_name}`;

    const summary = document.getElementById("model-summary");
    const stats = [
      [m.model_name, "Chosen model"],
      [pct(m.test_accuracy), "Test accuracy"],
      [m.test_macro_f1.toFixed(3), "Test macro F1"],
      [m.rows.train, "Training rows"],
      [m.rows.test, "Test rows"],
      [m.trained_at, "Trained at"],
    ];
    summary.replaceChildren(...stats.map(([value, label]) => {
      const box = el("div", undefined, "stat");
      box.append(el("b", String(value)), el("span", label));
      return box;
    }));

    const comp = document.getElementById("comparison");
    const head = el("tr");
    ["Model", "Mean F1", "Std"].forEach((h) => head.append(el("th", h)));
    comp.replaceChildren(head);
    Object.entries(m.model_comparison).forEach(([name, s]) => {
      const row = el("tr", undefined, name === m.model_name ? "chosen" : "");
      row.append(
        el("td", name === m.model_name ? `${name} (chosen)` : name),
        el("td", s.cv_f1_mean.toFixed(4)),
        el("td", s.cv_f1_std.toFixed(4)),
      );
      comp.append(row);
    });

    const cm = document.getElementById("confusion");
    const top = el("tr");
    top.append(el("th", "Actual \u2193 / Predicted \u2192"));
    m.class_names.forEach((c) => top.append(el("th", c)));
    cm.replaceChildren(top);
    m.confusion_matrix.forEach((counts, i) => {
      const row = el("tr");
      row.append(el("th", m.class_names[i]));
      counts.forEach((n, j) => row.append(el("td", String(n), i === j ? "diag" : "")));
      cm.append(row);
    });
  } catch (err) {
    pill.textContent = "Model info unavailable";
  }
}

// ---------- form helpers ----------
function readForm() {
  const payload = {};
  inputs.forEach((input) => {
    input.classList.remove("bad");
    // Empty or unreadable boxes are left out, so the API reports them as missing.
    if (input.value.trim() !== "") payload[input.name] = Number(input.value);
  });
  return payload;
}

function markBadFields(details) {
  inputs.forEach((input) => {
    // Whole-word match, so "ash" does not also mark "alcalinity_of_ash".
    const pattern = new RegExp(`\\b${input.name}\\b`);
    const named = details.some((d) => pattern.test(d));
    if (named || input.value.trim() === "") input.classList.add("bad");
  });
}

function fillForm(features) {
  inputs.forEach((input) => {
    input.value = features[input.name];
    input.classList.remove("bad");
  });
}

// ---------- prediction ----------
function showResult(data) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result").hidden = false;
  document.getElementById("result-class").textContent = data.predicted_class;
  document.getElementById("result-confidence").textContent =
    `Confidence ${pct(data.confidence)} \u00b7 model: ${data.model}`;

  const truth = document.getElementById("result-truth");
  if (loadedSample) {
    const match = loadedSample.true_class === data.predicted_class;
    truth.textContent = `True class of this test wine: ${loadedSample.true_class} ` +
      (match ? "\u2713 correct" : "\u2717 wrong");
    truth.className = `truth ${match ? "match" : "miss"}`;
    truth.hidden = false;
  } else {
    truth.hidden = true;
  }

  const bars = document.getElementById("prob-bars");
  bars.replaceChildren(...Object.entries(data.probabilities).map(([name, p]) => {
    const row = el("div", undefined, "bar-row");
    const track = el("div", undefined, "bar-track");
    const fill = el("div", undefined, "bar-fill");
    fill.style.width = pct(p);
    track.append(fill);
    row.append(el("span", name), track, el("span", pct(p)));
    return row;
  }));

  history.unshift(`${data.predicted_class} (${pct(data.confidence)})` +
    (loadedSample ? ` \u2013 true: ${loadedSample.true_class}` : ""));
  history.length = Math.min(history.length, 5);
  document.getElementById("history").replaceChildren(...history.map((h) => el("li", h)));
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = form.querySelector("button.primary");
  button.disabled = true;
  showList("errors", []);
  showList("warnings", []);
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm()),
    });
    const data = await res.json();
    if (!res.ok) {
      const details = data.details || [];
      showList("errors", [data.error, ...details]);
      markBadFields(details);
      return;
    }
    showResult(data);
    showList("warnings", data.warnings);
  } catch (err) {
    showList("errors", ["Could not reach the prediction service."]);
  } finally {
    button.disabled = false;
  }
});

// Editing any box means the form no longer holds the original test wine.
inputs.forEach((input) => input.addEventListener("input", () => { loadedSample = null; }));

document.getElementById("sample-btn").addEventListener("click", async () => {
  showList("errors", []);
  try {
    const res = await fetch("/api/sample");
    if (!res.ok) throw new Error();
    loadedSample = await res.json();
    fillForm(loadedSample.features);
  } catch (err) {
    showList("errors", ["Could not load a test wine."]);
  }
});

document.getElementById("reset-btn").addEventListener("click", () => {
  loadedSample = null;
  inputs.forEach((input) => {
    input.value = input.dataset.median;
    input.classList.remove("bad");
  });
  showList("errors", []);
  showList("warnings", []);
});

loadModelInfo();
