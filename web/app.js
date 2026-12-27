import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const MODEL_URL =
  "https://REPLACE-WITH-YOUR-R2-PUBLIC-HOST/panns-fold1.onnx";
const TARGET_SAMPLE_RATE = 32000;
const TARGET_SAMPLES = TARGET_SAMPLE_RATE * 5;

const audioInput = document.querySelector("#audio");
const runButton = document.querySelector("#run");
const statusElement = document.querySelector("#status");
const resultsElement = document.querySelector("#results");

let session = null;
let uploadArray = null;
let labelsConfig = null;

async function loadModel() {
  if (MODEL_URL.includes("REPLACE-WITH-YOUR-R2")) {
    throw new Error(
      "Model URL is not configured. Place panns-fold1.onnx in R2 and set MODEL_URL."
    );
  }

  labelsConfig = await fetch("./models/panns-fold1.json").then((response) => {
    if (!response.ok) {
      throw new Error(`Could not load label metadata: ${response.status}`);
    }
    return response.json();
  });
  statusElement.textContent = "Downloading PANNs model...";
  session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: ["webgpu", "wasm"],
  });
  statusElement.textContent = "Model ready.";
  if (uploadArray) {
    runButton.disabled = false;
  }
}

async function readAndResample(file) {
  const bytes = await file.arrayBuffer();
  const audioContext = new AudioContext();
  const decoded = await audioContext.decodeAudioData(bytes);
  const channels = decoded.numberOfChannels;
  const samples = new Float32Array(decoded.length);

  for (let channel = 0; channel < channels; channel += 1) {
    const channelData = decoded.getChannelData(channel);
    for (let index = 0; index < channelData.length; index += 1) {
      samples[index] += channelData[index] / channels;
    }
  }

  let resampled;
  if (decoded.sampleRate === TARGET_SAMPLE_RATE) {
    resampled = samples;
  } else {
    const offline = new OfflineAudioContext(
      1,
      Math.ceil(samples.length * TARGET_SAMPLE_RATE / decoded.sampleRate),
      TARGET_SAMPLE_RATE
    );
    const buffer = offline.createBuffer(1, samples.length, decoded.sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = offline.createBufferSource();
    source.buffer = buffer;
    source.connect(offline.destination);
    source.start();
    const rendered = await offline.startRendering();
    resampled = rendered.getChannelData(0);
  }

  await audioContext.close();

  const fixed = new Float32Array(TARGET_SAMPLES);
  fixed.set(resampled.subarray(0, TARGET_SAMPLES));
  return fixed;
}

function softmax(logits) {
  const values = Array.from(logits);
  const maximum = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

async function runPrediction() {
  if (!session || !uploadArray) {
    return;
  }

  runButton.disabled = true;
  resultsElement.replaceChildren();
  statusElement.textContent = "Analyzing sound...";

  const tensor = new ort.Tensor("float32", uploadArray, [1, TARGET_SAMPLES]);
  const output = await session.run({ waveform: tensor });
  const logits = output.logits.data;
  const probabilities = softmax(logits);
  const ranked = probabilities
    .map((probability, index) => ({ probability, index }))
    .sort((left, right) => right.probability - left.probability)
    .slice(0, 3);

  for (const result of ranked) {
    const item = document.createElement("li");
    item.textContent =
      `${labelsConfig.classes[result.index]}: ` +
      `${(result.probability * 100).toFixed(1)}%`;
    resultsElement.appendChild(item);
  }

  statusElement.textContent = "Done.";
  runButton.disabled = false;
}

audioInput.addEventListener("change", async () => {
  const file = audioInput.files?.[0];
  if (!file) {
    return;
  }

  runButton.disabled = true;
  statusElement.textContent = "Preparing audio...";
  try {
    uploadArray = await readAndResample(file);
    statusElement.textContent = session ? "Audio ready." : "Loading model...";
    runButton.disabled = !session;
  } catch (error) {
    statusElement.textContent = `Audio error: ${error.message}`;
  }
});

runButton.addEventListener("click", runPrediction);

loadModel().catch((error) => {
  statusElement.textContent = `Model error: ${error.message}`;
});
