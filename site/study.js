/* All comparisons use the six measured validation runs in the results table. */
document.documentElement.classList.add("js");

const comparison = document.getElementById("comparison");
const reveal = document.getElementById("reveal");
reveal.addEventListener("input", () => {
  comparison.style.setProperty("--split", reveal.value + "%");
  reveal.setAttribute("aria-valuetext", reveal.value + " percent camera image");
});

const configurations = Array.from(document.querySelectorAll(".result-table tbody tr"), row => ({
  row,
  model: row.cells[0].textContent,
  accuracy: Number.parseFloat(row.cells[2].textContent),
  time: Number(row.dataset.time)
}));

function updateBudget(limit) {
  const eligible = configurations.filter(config => config.time <= limit);
  const winner = eligible.reduce((best, run) => run.accuracy > best.accuracy ? run : best);
  for (const config of configurations) {
    const selected = config === winner;
    config.row.classList.toggle("picked", selected);
    let status = "Within";
    if (config.time > limit) status = "Over";
    if (selected) status = "Best within limit";
    config.row.querySelector(".qual").textContent = status;
  }
  document.getElementById("limit-readout").textContent = limit;
  document.getElementById("winner").textContent = winner.model;
  document.getElementById("winner-score").firstChild.textContent = winner.accuracy.toFixed(2);
  document.getElementById("winner-time").firstChild.textContent = winner.time.toFixed(2) + " ";
  document.getElementById("budget-note").textContent = limit === 50
    ? "Five of six configurations met the 50 ms limit. Both models scored highest at the middle input size."
    : "Under a hypothetical 20 ms limit, four configurations qualify. PIDNet-S at 1024 × 576 has the highest mIoU among them.";
}

const budgetControls = document.querySelectorAll('input[name="budget"]');
for (const control of budgetControls) {
  control.addEventListener("change", () => updateBudget(Number(control.value)));
}

const slideDescriptions = [
  "Opening slide. Which model best balances accuracy and speed? A road camera image illustrates the task.",
  "SegFormer-B0 uses features at several image scales. PIDNet-S combines three convolutional branches.",
  "The experiment used seven thousand BDD100K training images and one thousand validation images. Both models trained for ten thousand steps.",
  "Of the three tested input sizes, 1024 by 576 gave both models their highest validation mean IoU.",
  "SegFormer led on accuracy within fifty milliseconds. PIDNet at the same input size was approximately three times faster.",
  "PIDNet scored higher on road. SegFormer had the higher average IoU across all nineteen classes.",
  "Both models missed rider, motorcycle, and train pixels at 1024 by 576. Riders were most often labeled person.",
  "SegFormer at 1024 by 576 was the most accurate qualifying configuration. A follow-up could sample rare classes more often during training.",
  "Thank you."
];

const viewer = document.getElementById("viewer");
const menu = document.getElementById("slide-select");
const previous = document.getElementById("prev-slide");
const next = document.getElementById("next-slide");
const image = document.getElementById("slide-image");
const count = document.getElementById("slide-count");
let currentSlide = 0;

function showSlide(index) {
  currentSlide = Math.max(0, Math.min(slideDescriptions.length - 1, index));
  const number = currentSlide + 1;
  image.alt = slideDescriptions[currentSlide];
  image.src = "./slides/slide-" + String(number).padStart(2, "0") + ".png";
  count.textContent = number + " / " + slideDescriptions.length;
  menu.value = String(currentSlide);
  previous.disabled = currentSlide === 0;
  next.disabled = number === slideDescriptions.length;
}

previous.addEventListener("click", () => showSlide(currentSlide - 1));
next.addEventListener("click", () => showSlide(currentSlide + 1));
menu.addEventListener("change", () => showSlide(Number(menu.value)));
viewer.addEventListener("keydown", event => {
  if (event.target !== viewer || event.ctrlKey || event.altKey || event.metaKey) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    showSlide(currentSlide + (event.key === "ArrowLeft" ? -1 : 1));
  }
});
window.addEventListener("pageshow", () => {
  const selected = document.querySelector('input[name="budget"]:checked');
  updateBudget(Number(selected.value));
  showSlide(Number(menu.value));
});
