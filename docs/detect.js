// In-browser object detection with OWL-ViT (the "Object detection" tab).
// detect/meta.json is written by the object-detection project (src/export_demo.py):
//   model name, prompt template, the 80 COCO category names, default thresholds, and the COCO mAP.
// The page (index.html) only calls the functions returned at the bottom.
//
// The post-processing below follows the Python version (transformers' post_process_grounded_object_detection):
//   for every one of the 576 patch boxes, keep only the text with the highest score,
//   score = sigmoid(logit), drop boxes below the threshold, convert [cx, cy, w, h] (0-1) to pixels.
// Then overlapping boxes with the same label are merged (non-maximum suppression), so one object gets one box.
const ObjectDetector = (() => {
  const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

  let transformers = null;
  let meta = null;
  let tokenizer = null;
  let processor = null;
  let model = null;

  function progressReporter(onProgress) {
    return (event) => {
      if (event.status === "progress" && event.total) {
        onProgress(`Downloading the detection model… ${Math.round((event.loaded / event.total) * 100)}%`);
      }
    };
  }

  // The quantized model is about 156 MB, cached by the browser after the first visit.
  async function load(onProgress) {
    onProgress("Loading settings…");
    meta = await (await fetch("detect/meta.json", { cache: "no-cache" })).json();   // always read the latest settings

    onProgress("Loading Transformers.js…");
    transformers = await import(TRANSFORMERS_URL);
    transformers.env.allowLocalModels = false;

    tokenizer = await transformers.AutoTokenizer.from_pretrained(meta.model);
    processor = await transformers.AutoProcessor.from_pretrained(meta.model);
    model = await transformers.AutoModelForZeroShotObjectDetection.from_pretrained(meta.model, {
      dtype: "q8",
      progress_callback: progressReporter(onProgress),
    });
    return meta;
  }

  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }

  // Overlap of two boxes {xmin, ymin, xmax, ymax}: intersection area / union area, between 0 and 1
  function iou(a, b) {
    const width = Math.max(0, Math.min(a.xmax, b.xmax) - Math.max(a.xmin, b.xmin));
    const height = Math.max(0, Math.min(a.ymax, b.ymax) - Math.max(a.ymin, b.ymin));
    const intersection = width * height;
    const areaA = (a.xmax - a.xmin) * (a.ymax - a.ymin);
    const areaB = (b.xmax - b.xmin) * (b.ymax - b.ymin);
    return intersection / (areaA + areaB - intersection);
  }

  // Non-maximum suppression: go through the boxes from the highest score down,
  // keep a box unless it overlaps a kept box with the same label by more than iouThreshold.
  function nms(detections, iouThreshold) {
    const sorted = [...detections].sort((a, b) => b.score - a.score);
    const kept = [];
    for (const detection of sorted) {
      let duplicate = false;
      for (const other of kept) {
        if (other.label === detection.label && iou(other.box, detection.box) > iouThreshold) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) kept.push(detection);
    }
    return kept;
  }

  // labels: the names to look for, e.g. ["person", "red cup"]. Each is turned into a query
  // with the prompt template ("a photo of a person"), as in the Python evaluation.
  // Returns [{ label: "person", score: 0.43, box: { xmin, ymin, xmax, ymax } }, ...], best first,
  // with box coordinates in pixels of the original image.
  async function detect(imageUrl, labels, threshold) {
    const image = await transformers.RawImage.fromURL(imageUrl);
    const queries = labels.map((label) => meta.prompt.replace("{}", label));

    const textInputs = tokenizer(queries, { padding: true, truncation: true });
    const { pixel_values } = await processor(image);
    const output = await model({ ...textInputs, pixel_values });

    const [, numBoxes, numQueries] = output.logits.dims;   // [1, 576, N]
    const logits = output.logits.data;
    const boxes = output.pred_boxes.data;                   // [1, 576, 4], cx, cy, w, h between 0 and 1

    const detections = [];
    for (let j = 0; j < numBoxes; j++) {
      // the query with the highest logit is this box's label
      let best = 0;
      for (let k = 1; k < numQueries; k++) {
        if (logits[j * numQueries + k] > logits[j * numQueries + best]) best = k;
      }
      const score = sigmoid(logits[j * numQueries + best]);
      if (score < threshold) continue;

      const [cx, cy, w, h] = boxes.subarray(j * 4, j * 4 + 4);
      detections.push({
        label: labels[best],
        score,
        box: {
          xmin: Math.max(0, (cx - w / 2) * image.width),
          ymin: Math.max(0, (cy - h / 2) * image.height),
          xmax: Math.min(image.width, (cx + w / 2) * image.width),
          ymax: Math.min(image.height, (cy + h / 2) * image.height),
        },
      });
    }
    return nms(detections, meta.nms_iou);
  }

  return { load, detect };
})();
