let classifiedResults = []; // {file, prediction, name, folderHandle, folderName, excluded?}
const alertBar = document.getElementById("alert-bar");
const statusLine = document.getElementById("status-line");

// Modal
const modal = document.getElementById("img-modal");
const modalImg = document.getElementById("modal-img");
const modalCaption = document.getElementById("modal-caption");
const modalClose = document.getElementById("modal-close");

modalClose.onclick = () => {
  modal.style.display = "none";
  document.body.style.overflow = "auto";
};

modal.onclick = (e) => {
  if (e.target === modal) {
    modal.style.display = "none";
    document.body.style.overflow = "auto";
  }
};

// UI helpers
function getCounts() {
  const total = classifiedResults.length;
  const excluded = classifiedResults.filter((x) => x.excluded).length;
  const remaining = total - excluded;
  const leftKept = classifiedResults.filter(
    (x) => !x.excluded && x.prediction === "left"
  ).length;
  const rightKept = classifiedResults.filter(
    (x) => !x.excluded && x.prediction === "right"
  ).length;
  return { total, excluded, remaining, leftKept, rightKept };
}

function refreshCountersUI() {
  const { leftKept, rightKept, total, remaining } = getCounts();
  document.getElementById("left-count").innerText = `Left: ${leftKept}`;
  document.getElementById("right-count").innerText = `Right: ${rightKept}`;
  document.getElementById(
    "total-count"
  ).innerText = `Total: ${total} (Remaining: ${remaining})`;
}

function showAlert(msg, isError = false) {
  alertBar.innerText = msg;
  alertBar.className = isError ? "error" : "";
  alertBar.style.display = "block";
  clearTimeout(alertBar._timeout);
  alertBar._timeout = setTimeout(() => {
    alertBar.style.display = "none";
  }, 3500);
}

function setStatus(msg) {
  statusLine.textContent = msg || "";
}

function clearAlert() {
  alertBar.style.display = "none";
}

function resetAllSections() {
  classifiedResults = [];
  document.getElementById("left-section").innerHTML = "";
  document.getElementById("right-section").innerHTML = "";
  document.getElementById("total-count").innerText = "Total: 0";
  document.getElementById("left-count").innerText = "Left: 0";
  document.getElementById("right-count").innerText = "Right: 0";
  document.getElementById("progress-bar").style.width = "0%";
  document.getElementById("progress-bar").setAttribute("aria-valuenow", "0");
  document.getElementById("progress-number").innerText = "";
  setStatus("");
  clearAlert();
}

async function getImagesFromFolderAndSubfolders(
  dirHandle,
  basePath = "",
  results = []
) {
  for await (const entry of dirHandle.values()) {
    if (
      entry.kind === "file" &&
      (entry.name.endsWith(".jpg") ||
        entry.name.endsWith(".jpeg") ||
        entry.name.endsWith(".png") ||
        entry.name.endsWith(".JPG") ||
        entry.name.endsWith(".SVG"))
    ) {
      results.push({
        entry,
        fileName: entry.name,
        folderHandle: dirHandle,
        folderPath: basePath,
        folderName: dirHandle.name,
      });
    } else if (entry.kind === "directory") {
      await getImagesFromFolderAndSubfolders(
        entry,
        basePath ? basePath + "/" + entry.name : entry.name,
        results
      );
    }
  }
  return results;
}

document.getElementById("clear-queue").onclick = resetAllSections;

// FS helpers
async function ensureSubdir(parentHandle, name) {
  return await parentHandle.getDirectoryHandle(name, { create: true });
}

async function saveBlobToDir(dirHandle, filename, blob) {
  const fileHandle = await dirHandle.getFileHandle(filename, { create: true });
  const writable = await fileHandle.createWritable();
  await writable.write(blob);
  await writable.close();
}

async function fetchTorsoBlob(file) {
  const fd = new FormData();
  fd.append("file", file, file.name);
  const resp = await fetch("/torso/", {
    method: "POST",
    body: fd,
  });
  if (!resp.ok) {
    const msg = await resp.text();
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  return await resp.blob();
}

// Create thumbnail element with remove button
function createThumbnailElement(file, fileName, prediction) {
  const imgURL = URL.createObjectURL(file);
  const container = document.createElement("div");
  container.classList.add("thumbnail");

  const media = document.createElement("div");
  media.className = "thumb-media";

  const img = document.createElement("img");
  img.src = imgURL;
  img.alt = `Preview ${fileName}`;
  img.className = "thumb-img";

  const removeBtn = document.createElement("button");
  removeBtn.className = "remove-btn";
  removeBtn.type = "button";
  removeBtn.title = "Exclude this image";
  removeBtn.setAttribute("aria-label", `Exclude ${fileName}`);
  removeBtn.textContent = "×";

  const nameSpan = document.createElement("span");
  nameSpan.className = "thumb-name";
  nameSpan.textContent = fileName;

  media.appendChild(img);
  media.appendChild(removeBtn);
  container.appendChild(media);
  container.appendChild(nameSpan);

  removeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const idx = classifiedResults.findIndex(
      (it) => it.name === fileName && it.file === file
    );
    if (idx !== -1) classifiedResults[idx].excluded = true;
    container.remove();
    refreshCountersUI();
  });

  media.addEventListener("click", () => {
    modalImg.src = imgURL;
    modalCaption.innerText = fileName;
    modal.style.display = "flex";
    document.body.style.overflow = "hidden";
  });

  return container;
}

document.getElementById("pick-folder").onclick = async () => {
  resetAllSections();
  const leftSection = document.getElementById("left-section");
  const rightSection = document.getElementById("right-section");
  let total = 0,
    left = 0,
    right = 0,
    processed = 0;
  let fileEntries = [];

  try {
    const dirHandle = await window.showDirectoryPicker();
    setStatus("Scanning folder and subfolders…");
    fileEntries = await getImagesFromFolderAndSubfolders(dirHandle);
  } catch (e) {
    showAlert("Folder selection cancelled.", true);
    setStatus("");
    return;
  }

  total = fileEntries.length;
  document.getElementById("total-count").innerText = `Total: ${total}`;
  document.getElementById("progress-number").innerText = `0 / ${total}`;

  if (total === 0) {
    showAlert("No images found!", true);
    setStatus("");
    return;
  }

  setStatus("Classifying images into left and right…");

  for (const fileObj of fileEntries) {
    const file = await fileObj.entry.getFile();
    const formData = new FormData();
    formData.append("file", file, fileObj.fileName);

    try {
      const response = await fetch("/predict/", {
        method: "POST",
        body: formData,
      });
      const result = await response.json();

      if (!response.ok) throw new Error(result.error || "Prediction failed");

      const record = {
        file,
        prediction: result.prediction,
        name: fileObj.fileName,
        folderHandle: fileObj.folderHandle,
        folderName: fileObj.folderName,
        excluded: false,
      };
      classifiedResults.push(record);

      const thumb = createThumbnailElement(
        file,
        fileObj.fileName,
        result.prediction
      );

      if (result.prediction === "left") {
        leftSection.appendChild(thumb);
        left++;
        document.getElementById("left-count").innerText = `Left: ${left}`;
      } else {
        rightSection.appendChild(thumb);
        right++;
        document.getElementById("right-count").innerText = `Right: ${right}`;
      }
      refreshCountersUI();
    } catch (e) {
      console.error(e);
      showAlert("Error processing: " + fileObj.fileName, true);
    }

    processed++;
    const percent = Math.round((processed / total) * 100);
    document.getElementById("progress-bar").style.width = percent + "%";
    document
      .getElementById("progress-bar")
      .setAttribute("aria-valuenow", String(percent));
    document.getElementById(
      "progress-number"
    ).innerText = `${processed} / ${total}`;
  }

  setStatus(
    "Classification complete. Click 'Save Sorted Images' to write files and extract torsos."
  );
  refreshCountersUI();

  if (processed === total) {
    showAlert(`Done! Sorted ${total} images.`);
  }
};

document.getElementById("save-results").onclick = async () => {
  if (classifiedResults.length === 0) {
    showAlert("No results to save! Please classify images first.", true);
    return;
  }

  try {
    setStatus("Preparing folders…");

    const kept = classifiedResults.filter((x) => !x.excluded);
    const { leftKept, rightKept, remaining } = getCounts();

    const byFolder = new Map();
    for (const item of kept) {
      const key = item.folderHandle;
      if (!byFolder.has(key))
        byFolder.set(key, {
          handle: item.folderHandle,
          name: item.folderName,
          items: [],
        });
      byFolder.get(key).items.push(item);
    }

    let written = 0;
    for (const { handle, name, items } of byFolder.values()) {
      const sortedDir = await handle.getDirectoryHandle(name + "_sorted", {
        create: true,
      });
      const leftDir = await ensureSubdir(sortedDir, "left");
      const rightDir = await ensureSubdir(sortedDir, "right");
      const leftTorsoDir = await ensureSubdir(leftDir, "extracted_torso");
      const rightTorsoDir = await ensureSubdir(rightDir, "extracted_torso");

      setStatus("Processing…");
      for (const item of items) {
        const sideDir = item.prediction === "left" ? leftDir : rightDir;
        const fileHandle = await sideDir.getFileHandle(item.name, {
          create: true,
        });
        const writable = await fileHandle.createWritable();
        await writable.write(await item.file.arrayBuffer());
        await writable.close();
        written++;
      }

      setStatus("Processing…");
      for (const item of items) {
        try {
          const torsoBlob = await fetchTorsoBlob(item.file);
          const _base = item.name.replace(/.[^.]+$/, "");
          const torsoName = `${_base}.jpg`;
          const torsoDir =
            item.prediction === "left" ? leftTorsoDir : rightTorsoDir;
          await saveBlobToDir(torsoDir, torsoName, torsoBlob);
        } catch (torsoErr) {
          console.warn("Torso extraction failed for", item.name, torsoErr);
        }
      }
    }

    const excluded = classifiedResults.filter((x) => x.excluded).length;
    const sortedLeft = leftKept;
    const sortedRight = rightKept;
    setStatus(
      `All files written. Sorted ${written} images (Left: ${sortedLeft}, Right: ${sortedRight}). Skipped ${excluded}.`
    );
    showAlert(`Sorted ${written} images. Skipped ${excluded}.`);
  } catch (e) {
    console.error(e);
    setStatus("Saving failed.");
    showAlert("Saving cancelled or failed.", true);
  }
};

// ===== Tabs (ARIA) =====
const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll('[role="tabpanel"]');

function activateTab(newTab) {
  tabs.forEach((t) => {
    const selected = t === newTab;
    t.classList.toggle("active", selected);
    t.setAttribute("aria-selected", selected ? "true" : "false");
    const panelId = t.getAttribute("aria-controls");
    const panel = document.getElementById(panelId);
    if (panel) panel.hidden = !selected;
  });
}

tabs.forEach((tab) => {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", (e) => {
    const list = Array.from(tabs);
    const idx = list.indexOf(tab);
    let next = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      next = list[(idx + 1) % list.length];
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      next = list[(idx - 1 + list.length) % list.length];
    } else if (e.key === "Home") {
      next = list[0];
    } else if (e.key === "End") {
      next = list[list.length - 1];
    }
    if (next) {
      e.preventDefault();
      next.focus();
      activateTab(next);
    }
  });
});

// ===== Search tab logic - Updated with new features =====
const searchFile = document.getElementById("search-file");
const uploadAreas = document.querySelectorAll(".upload-area");
const uploadPlaceholder = document.getElementById("upload-placeholder");
const imagePreviewContainer = document.getElementById(
  "image-preview-container"
);
const searchPreviews = document.querySelectorAll(".preview-image");
const removeImageBtn = document.getElementById("remove-image");
const processBtn = document.getElementById("process-btn");
const identifyBtn = document.getElementById("identify-btn"); // Now serves as "Analyse" button
const classificationResult = document.getElementById("classification-result");
const identificationResults = document.getElementById("identification-results");
const searchStatus = document.getElementById("search-status");

// New elements for prediction modification
const modifyPredictionSection = document.getElementById(
  "modify-prediction-section"
);
const modifyPredictionBtn = document.getElementById("modify-prediction-btn");
const predictionEditor = document.getElementById("prediction-editor");
const predLeftRadio = document.getElementById("pred-left");
const predRightRadio = document.getElementById("pred-right");
const confirmPredictionBtn = document.getElementById("confirm-prediction");
const cancelPredictionBtn = document.getElementById("cancel-prediction");

// New elements for folder selection
const folderSelectionSection = document.getElementById(
  "folder-selection-section"
);
const selectFolderBtn = document.getElementById("select-folder-btn");
const folderPathDisplay = document.getElementById("folder-path-display");

// New elements for slider
const confidenceSlider = document.getElementById("confidence-slider");
const sliderValue = document.getElementById("slider-value");

let currentUploadedFile = null;
let currentClassification = null;
let originalPrediction = null;
let selectedSortedFolder = null;
let currentMatches = [];
let minConfidenceThreshold = 8;

function clearSearchState() {
  currentUploadedFile = null;
  currentClassification = null;
  originalPrediction = null;
  selectedSortedFolder = null;
  currentMatches = [];

  searchFile.value = "";
  uploadPlaceholder.style.display = "block";
  imagePreviewContainer.style.display = "none";
  processBtn.disabled = true;
  identifyBtn.disabled = true;
  classificationResult.innerHTML = "";
  classificationResult.className = "result-display";
  modifyPredictionSection.style.display = "none";
  predictionEditor.style.display = "none";
  folderSelectionSection.style.display = "none";
  folderPathDisplay.textContent = "No folder selected";
  identificationResults.innerHTML =
    '<div class="no-results">Upload and process an image to identify tigers</div>';
  searchStatus.textContent = "";
}

function showImagePreview(file) {
  const url = URL.createObjectURL(file);
  searchPreviews.forEach((searchPreview) => {
    searchPreview.src = url;
  });
  uploadPlaceholder.style.display = "none";
  imagePreviewContainer.style.display = "block";
  processBtn.disabled = false;
}

function setSearchStatus(message, isError = false) {
  searchStatus.textContent = message;
  searchStatus.style.color = isError ? "#dc2626" : "#3b82f6";
}

function showClassificationResult(prediction, isError = false) {
  classificationResult.className = `result-display ${
    isError ? "error" : "success"
  }`;

  if (isError) {
    classificationResult.textContent = prediction;
    modifyPredictionSection.style.display = "none";
    folderSelectionSection.style.display = "none";
  } else {
    const status =
      originalPrediction && originalPrediction !== prediction
        ? " (Modified)"
        : "";
    classificationResult.textContent = `Classification: ${prediction.toUpperCase()}${status}`;
    modifyPredictionSection.style.display = "block";
    folderSelectionSection.style.display = "block";
  }
}

function showPredictionEditor() {
  predictionEditor.style.display = "block";
  // Set current prediction as selected
  if (currentClassification === "left") {
    predLeftRadio.checked = true;
  } else {
    predRightRadio.checked = true;
  }
}

function hidePredictionEditor() {
  predictionEditor.style.display = "none";
}

async function selectSortedFolder() {
  try {
    const dirHandle = await window.showDirectoryPicker();
    selectedSortedFolder = dirHandle;
    folderPathDisplay.textContent = `📁 Selected: ${dirHandle.name}`;
    folderPathDisplay.className = "folder-path-display selected";
    setSearchStatus(`Folder selected: ${dirHandle.name}`);
  } catch (error) {
    if (error.name !== "AbortError") {
      setSearchStatus("Failed to select folder", true);
      console.error("Folder selection error:", error);
    }
  }
}

function generateMockMatches() {
  return new Promise((resolve) => {
    setTimeout(() => {
      const matches = mockTigerDatabase
        .map((tiger) => ({
          ...tiger,
          confidence: tiger.confidence + Math.floor(Math.random() * 10 - 5),
        }))
        .sort((a, b) => b.confidence - a.confidence);
      resolve(matches);
    }, 1500);
  });
}

function filterAndDisplayMatches(matches) {
  const filteredMatches = matches.filter(
    (match) => match.confidence >= minConfidenceThreshold
  );

  if (filteredMatches.length === 0) {
    identificationResults.innerHTML = `
      <div class="no-results">
        No matches found with confidence ≥ ${minConfidenceThreshold}%. 
        Try lowering the threshold.
      </div>
    `;
    return;
  }

  const resultsHTML = filteredMatches
    .map((match) => {
      const confidenceClass =
        match.confidence >= 85
          ? "confidence-high"
          : match.confidence >= 70
          ? "confidence-medium"
          : "confidence-low";

      return `
      <div class="match-item">
        <img src="${match.image}" alt="${match.name}" class="match-image">
        <div class="match-info">
          <div class="match-name">${match.name}</div>
          <div class="match-confidence confidence-high">${match.confidence}% match</div>
        </div>
      </div>
    `;
    })
    .join("");

  identificationResults.innerHTML = `
    <div class="tiger-matches">
      <h4 style="margin: 0 0 12px 0; color: #374151;">
        Closest Matches (${filteredMatches.length}/${matches.length} shown):
      </h4>
      ${resultsHTML}
    </div>
  `;
}

// Event Listeners
uploadAreas.forEach((uploadArea) => {
  uploadArea.addEventListener("click", () => {
    searchFile.click();
  });
  uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = "#88b8fe";
    uploadArea.style.background = "#f8faff";
  });

  uploadArea.addEventListener("dragleave", (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = "#c9dffb";
    uploadArea.style.background = "";
  });

  uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = "#c9dffb";
    uploadArea.style.background = "";

    const files = e.dataTransfer.files;
    if (files.length > 0) {
      const file = files[0];
      if (file.type.startsWith("image/")) {
        currentUploadedFile = file;
        showImagePreview(file);
        setSearchStatus("Image uploaded successfully");
      } else {
        setSearchStatus("Please upload a valid image file", true);
      }
    }
  });
});

// Search Modal Elements
const searchModal = document.getElementById("search-img-modal");
const searchModalImg = document.getElementById("search-modal-img");
const searchModalCaption = document.getElementById("search-modal-caption");
const searchModalClose = document.getElementById("search-modal-close");

// Search Modal Event Listeners
searchModalClose.onclick = () => {
  searchModal.style.display = "none";
  document.body.style.overflow = "auto";
};

searchModal.onclick = (e) => {
  if (e.target === searchModal) {
    searchModal.style.display = "none";
    document.body.style.overflow = "auto";
  }
};

// Function to open search modal
function openSearchModal(imageSrc, caption) {
  searchModalImg.src = imageSrc;
  searchModalCaption.innerText = caption;
  searchModal.style.display = "flex";
  document.body.style.overflow = "hidden";
}

// Event delegation for search preview modal
document.addEventListener("click", function (e) {
  if (e.target && e.target.id === "search-preview") {
    e.preventDefault(); // stop default link/button behavior if any
    e.stopPropagation();

    if (e.target.src && e.target.src !== "") {
      let fileName = "Uploaded Image";

      // Try to get filename from currentUploadedFile or file input
      if (currentUploadedFile && currentUploadedFile.name) {
        fileName = currentUploadedFile.name;
      } else {
        const fileInput = document.getElementById("search-file");
        if (fileInput && fileInput.files && fileInput.files[0]) {
          fileName = fileInput.files[0].name;
        }
      }

      openSearchModal(e.target.src, fileName);
    }
  }
});

// Close modal with Escape key
document.addEventListener("keydown", function (e) {
  if (e.key === "Escape") {
    if (searchModal.style.display === "flex") {
      searchModal.style.display = "none";
      document.body.style.overflow = "auto";
    }
  }
});

searchFile.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) {
    if (file.type.startsWith("image/")) {
      currentUploadedFile = file;
      showImagePreview(file);
      setSearchStatus("Image uploaded successfully");
    } else {
      setSearchStatus("Please upload a valid image file", true);
      clearSearchState();
    }
  }
});

removeImageBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  clearSearchState();
  setSearchStatus("Image removed");
});

processBtn.addEventListener("click", async () => {
  if (!currentUploadedFile) {
    setSearchStatus("No image to process", true);
    return;
  }

  processBtn.disabled = true;
  processBtn.innerHTML =
    '<span class="loading"><span class="spinner"></span>Processing...</span>';
  setSearchStatus("Classifying image...");

  const formData = new FormData();
  formData.append("file", currentUploadedFile);

  try {
    const response = await fetch("/predict/", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.error || "Classification failed");
    }

    currentClassification = result.prediction;
    originalPrediction = result.prediction;
    showClassificationResult(result.prediction);
    identifyBtn.disabled = false; // Enable the Analyse button
    setSearchStatus(
      "Classification complete - You can modify prediction or select folder"
    );
  } catch (error) {
    showClassificationResult(`Error: ${error.message}`, true);
    setSearchStatus("Classification failed", true);
  } finally {
    processBtn.disabled = false;
    processBtn.textContent = "Process";
  }
});

// New event listeners for prediction modification
modifyPredictionBtn.addEventListener("click", () => {
  showPredictionEditor();
  setSearchStatus("Select the correct prediction and apply changes");
});

confirmPredictionBtn.addEventListener("click", () => {
  const selectedPrediction = document.querySelector(
    'input[name="prediction"]:checked'
  ).value;
  currentClassification = selectedPrediction;
  showClassificationResult(selectedPrediction);
  hidePredictionEditor();
  setSearchStatus(`Prediction updated to: ${selectedPrediction.toUpperCase()}`);
});

cancelPredictionBtn.addEventListener("click", () => {
  hidePredictionEditor();
  setSearchStatus("Prediction modification cancelled");
});

// New event listener for folder selection
selectFolderBtn.addEventListener("click", selectSortedFolder);

// Slider event listener
confidenceSlider.addEventListener("input", (e) => {
  minConfidenceThreshold = parseInt(e.target.value);
  sliderValue.textContent = minConfidenceThreshold;

  // If we have current matches, re-filter and display them
  if (currentMatches.length > 0) {
    filterAndDisplayMatches(currentMatches);
  }
});

// Helper function to extract images from torso folders
async function extractImagesFromTorsoFolders(folderStructure, prediction) {
  const images = [];

  for (const item of folderStructure) {
    if (item.type === "torso_folder" && item.side === prediction) {
      try {
        for await (const [fileName, fileHandle] of item.handle.entries()) {
          if (
            fileHandle.kind === "file" &&
            (fileName.toLowerCase().endsWith(".jpg") ||
              fileName.toLowerCase().endsWith(".jpeg") ||
              fileName.toLowerCase().endsWith(".png"))
          ) {
            const file = await fileHandle.getFile();
            images.push({
              folderName: item.folderName,
              fileName: fileName,
              file: file,
              path: `${item.path}/${fileName}`,
            });
          }
        }
      } catch (error) {
        console.warn(`Error extracting images from ${item.folderName}:`, error);
      }
    }
  }

  return images;
}

// Helper function to recursively scan folder structure
async function scanFolderStructure(folderHandle, basePath = "") {
  const structure = [];

  for await (const [name, handle] of folderHandle.entries()) {
    const currentPath = basePath ? `${basePath}/${name}` : name;

    if (handle.kind === "directory") {
      // Check if this is a sorted folder
      if (name.endsWith("_sorted")) {
        try {
          // Look for left/right subfolders
          const leftHandle = await handle
            .getDirectoryHandle("left")
            .catch(() => null);
          const rightHandle = await handle
            .getDirectoryHandle("right")
            .catch(() => null);

          if (leftHandle) {
            const torsoHandle = await leftHandle
              .getDirectoryHandle("extracted_torso")
              .catch(() => null);
            if (torsoHandle) {
              structure.push({
                type: "torso_folder",
                side: "left",
                folderName: name,
                path: `${currentPath}/left/extracted_torso`,
                handle: torsoHandle,
              });
            }
          }

          if (rightHandle) {
            const torsoHandle = await rightHandle
              .getDirectoryHandle("extracted_torso")
              .catch(() => null);
            if (torsoHandle) {
              structure.push({
                type: "torso_folder",
                side: "right",
                folderName: name,
                path: `${currentPath}/right/extracted_torso`,
                handle: torsoHandle,
              });
            }
          }
        } catch (error) {
          console.warn(`Error scanning ${name}:`, error);
        }
      } else {
        // Recursively scan subdirectories
        const subStructure = await scanFolderStructure(handle, currentPath);
        structure.push(...subStructure);
      }
    }
  }

  return structure;
}

// Enhanced function to extract images from torso folders and store original images
async function extractImagesFromTorsoFolders(folderStructure, prediction) {
  const images = [];
  const originalImages = [];

  for (const item of folderStructure) {
    if (item.type === "torso_folder" && item.side === prediction) {
      try {
        // Get the parent folder handle (go up from extracted_torso to left/right)
        const sideHandle = item.handle.parentHandle || item.sideHandle;

        // Try to access the parent folder to get original images
        const parentPath = item.path.replace("/extracted_torso", "");
        const folderNameOnly = item.folderName.replace("_sorted", "");

        // Extract torso images
        for await (const [fileName, fileHandle] of item.handle.entries()) {
          if (
            fileHandle.kind === "file" &&
            (fileName.toLowerCase().endsWith(".jpg") ||
              fileName.toLowerCase().endsWith(".jpeg") ||
              fileName.toLowerCase().endsWith(".png"))
          ) {
            const torsoFile = await fileHandle.getFile();

            // Try to find the corresponding original image
            let originalImageData = null;

            // Navigate up to the parent directory to find original images
            try {
              // Get parent folder handle by going up from extracted_torso
              const pathParts = item.path.split("/");
              let currentHandle = selectedSortedFolder;

              // Navigate to the side folder (left/right)
              for (let i = 0; i < pathParts.length - 2; i++) {
                if (pathParts[i]) {
                  currentHandle = await currentHandle.getDirectoryHandle(
                    pathParts[i]
                  );
                }
              }

              // Now we're in the side folder (left/right), look for the original image
              const sideHandle = await currentHandle.getDirectoryHandle(
                pathParts[pathParts.length - 2]
              );

              try {
                const originalFileHandle = await sideHandle.getFileHandle(
                  fileName
                );
                const originalFile = await originalFileHandle.getFile();
                const arrayBuffer = await originalFile.arrayBuffer();
                originalImageData = arrayBuffer;
              } catch (error) {
                console.warn(
                  `Original image not found for ${fileName}:`,
                  error
                );
              }
            } catch (error) {
              console.warn(
                `Error accessing parent folder for ${fileName}:`,
                error
              );
            }

            images.push({
              folderName: folderNameOnly,
              fileName: fileName,
              file: torsoFile,
              path: `${parentPath}/${fileName}`,
              originalImageData: originalImageData,
            });

            // Store original image data for serving
            if (originalImageData) {
              originalImages.push({
                folderName: folderNameOnly,
                fileName: fileName,
                imageData: originalImageData,
              });
            }
          }
        }
      } catch (error) {
        console.warn(`Error extracting images from ${item.folderName}:`, error);
      }
    }
  }

  // Store original images globally for the Flask route to access
  window.storedOriginalImages = originalImages;

  return images;
}

// Updated analyse button event listener
identifyBtn.addEventListener("click", async () => {
  if (!currentUploadedFile || !currentClassification) {
    setSearchStatus("Please process the image first", true);
    return;
  }

  if (!selectedSortedFolder) {
    setSearchStatus("Please select a sorted folder first", true);
    return;
  }

  identifyBtn.disabled = true;
  identifyBtn.innerHTML =
    '<span class="loading"><span class="spinner"></span>Analysing...</span>';
  setSearchStatus("Scanning folder structure...");

  identificationResults.innerHTML =
    '<div class="loading" style="justify-content: center; padding: 40px;"><span class="spinner"></span><span>Scanning folders...</span></div>';

  try {
    // Scan the folder structure
    setSearchStatus("Scanning folder structure...");
    const folderStructure = await scanFolderStructure(selectedSortedFolder);

    // Extract images from relevant torso folders (this now also stores original images)
    setSearchStatus("Extracting images from torso folders...");
    const torsoImages = await extractImagesFromTorsoFolders(
      folderStructure,
      currentClassification
    );

    if (torsoImages.length === 0) {
      identificationResults.innerHTML = `<div class="no-results">No ${currentClassification} torso images found in the selected folder structure.</div>`;
      setSearchStatus(`No ${currentClassification} torso folders found`, true);
      return;
    }

    setSearchStatus("Analysing tiger patterns...");
    identificationResults.innerHTML =
      '<div class="loading" style="justify-content: center; padding: 40px;"><span class="spinner"></span><span>Comparing with database images...</span></div>';

    // Send images to Flask for analysis
    const formData = new FormData();
    formData.append("prediction", currentClassification);
    formData.append("threshold", minConfidenceThreshold);
    formData.append("total_images", torsoImages.length);

    // Add all the torso images
    torsoImages.forEach((imageData, index) => {
      formData.append(`image_${index}`, imageData.file);
      formData.append(`folder_${index}`, imageData.folderName);
      formData.append(`filename_${index}`, imageData.fileName);

      // Add original image data if available
      if (imageData.originalImageData) {
        const blob = new Blob([imageData.originalImageData], {
          type: "image/jpeg",
        });
        formData.append(`original_${index}`, blob);
      }
    });

    const response = await fetch("/analyse_tigers_direct/", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.error || "Analysis failed");
    }

    // Display results
    displayTigerAnalysisResults(result);
    setSearchStatus(
      `Analysis complete - Found ${result.matches_found} matches out of ${result.total_processed} images`
    );
  } catch (error) {
    identificationResults.innerHTML =
      '<div class="no-results" style="color: #dc2626;">Analysis failed. Please try again.</div>';
    setSearchStatus("Analysis failed: " + error.message, true);
  } finally {
    identifyBtn.disabled = false;
    identifyBtn.textContent = "Analyse";
  }
});

// Updated display function to use base64 encoded images
function displayTigerAnalysisResults(result) {
  const { results, total_processed, matches_found, threshold } = result;

  if (!results || results.length === 0) {
    identificationResults.innerHTML = `
      <div class="no-results">
        No images found to compare in the selected folder.
      </div>
    `;
    return;
  }

  // Filter and sort
  const filtered = results.filter((r) => r.inliers >= threshold);

  if (filtered.length === 0) {
    identificationResults.innerHTML = `
      <div class="no-results">
        No matches found with score ≥ ${threshold}. Try lowering the threshold.
      </div>
    `;
    return;
  }

  // Sort: matches first, then by inliers desc
  const matches = filtered
    .filter((r) => r.is_match)
    .sort((a, b) => b.inliers - a.inliers);
  const nonMatches = filtered
    .filter((r) => !r.is_match)
    .sort((a, b) => b.inliers - a.inliers);
  const sorted = [...matches, ...nonMatches];

  // Take TOP 3 only
  const top3 = sorted.slice(0, 3);

  // Render cards with full names
  const cardsHTML = top3
    .map((item) => {
      const imageData =
        item.image_data ||
        "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iODAiIGhlaWdodD0iODAiIHZpZXdCb3g9IjAgMCA4MCA4MCIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHJlY3Qgd2lkdGg9IjgwIiBoZWlnaHQ9IjgwIiBmaWxsPSIjRjNGNEY2Ii8+Cjx0ZXh0IHg9IjQwIiB5PSI0NSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iIzlDQTNBRiIgZm9udC1zaXplPSIyNCI+8J+TuDwvdGV4dD4KPHN2Zz4K";
      const matchClass = item.is_match ? "match-positive" : "match-negative";
      const matchIcon = item.is_match ? "✅" : "❌";

      // Create cleaner folder and filename display
      const folderName = item.folder || "Unknown";
      const fileName = item.image || "Unknown";

      return `
      <div class="match-item ${matchClass}">
        <img src="${imageData}" 
             alt="${fileName}" 
             class="result-thumbnail"
             data-folder="${folderName}" 
             data-image="${fileName}" 
             data-inliers="${item.inliers}">
        
        <div class="match-info">
          <div class="match-name" title="${folderName} - ${fileName}">
            <strong>Folder:</strong> ${folderName}<br>
            <strong>Image:</strong> ${fileName}
          </div>
          
          <div class="match-details">
            <span class="inliers-count">${item.inliers} score</span>
            <span class="match-status">${matchIcon} ${
        item.is_match ? "SAME TIGER" : "DIFFERENT TIGERS"
      }</span>
          </div>
        </div>
      </div>
    `;
    })
    .join("");

  identificationResults.innerHTML = `
    <div class="tiger-matches">
      <div class="analysis-header">
        <h4>Top 3 Results</h4>
        <div class="analysis-summary">
          <span class="summary-stat">📊 Threshold: ${threshold}</span>
          <span class="summary-stat">🔍 Total Scanned: ${total_processed}</span>
        </div>
      </div>
      
      <div class="results-container">
        ${cardsHTML}
      </div>
    </div>
  `;

  // Store current results and initialize modal
  currentMatches = results;
  initializeImageModal();
}

// Initialize image modal functionality
function initializeImageModal() {
  // Remove existing event listeners
  const existingModal = document.getElementById("analysis-image-modal");
  if (existingModal) {
    existingModal.remove();
  }

  // Create modal HTML
  const modalHTML = `
    <div id="analysis-image-modal" class="analysis-modal">
      <span class="analysis-modal-close">&times;</span>
      <div class="analysis-modal-content">
        <img class="analysis-modal-image" id="analysis-modal-img">
        <div class="analysis-modal-caption">
          <h3 id="analysis-modal-title"></h3>
          <p id="analysis-modal-details"></p>
        </div>
      </div>
    </div>
  `;

  // Add modal to page
  document.body.insertAdjacentHTML("beforeend", modalHTML);

  const modal = document.getElementById("analysis-image-modal");
  const modalImg = document.getElementById("analysis-modal-img");
  const modalTitle = document.getElementById("analysis-modal-title");
  const modalDetails = document.getElementById("analysis-modal-details");
  const closeBtn = document.querySelector(".analysis-modal-close");

  // Add click event to all thumbnail images
  const thumbnails = document.querySelectorAll(
    ".result-thumbnail, .closest-thumbnail"
  );
  thumbnails.forEach((thumb) => {
    thumb.addEventListener("click", function () {
      const folder = this.getAttribute("data-folder");
      const image = this.getAttribute("data-image");
      const inliers = this.getAttribute("data-inliers");

      modal.style.display = "block";
      modalImg.src = this.src;
      modalTitle.textContent = `${folder} - ${image}`;
      modalDetails.innerHTML = `
        <strong>Score:</strong> ${inliers}<br>
        <strong>Folder:</strong> ${folder}<br>
        <strong>Filename:</strong> ${image}
      `;

      // Prevent body scrolling when modal is open
      document.body.style.overflow = "hidden";
    });
  });

  // Close modal events
  closeBtn.addEventListener("click", function () {
    modal.style.display = "none";
    document.body.style.overflow = "auto";
  });

  modal.addEventListener("click", function (e) {
    if (e.target === modal) {
      modal.style.display = "none";
      document.body.style.overflow = "auto";
    }
  });

  // Close modal with Escape key
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && modal.style.display === "block") {
      modal.style.display = "none";
      document.body.style.overflow = "auto";
    }
  });
}

// Update the slider event listener to work with new results
confidenceSlider.addEventListener("input", (e) => {
  minConfidenceThreshold = parseInt(e.target.value);
  sliderValue.textContent = minConfidenceThreshold;

  // If we have current analysis results, re-filter and display them
  if (
    currentMatches.length > 0 &&
    currentMatches[0].hasOwnProperty("inliers")
  ) {
    displayTigerAnalysisResults({
      results: currentMatches,
      total_processed: currentMatches.length,
      matches_found: currentMatches.filter((r) => r.is_match).length,
      threshold: minConfidenceThreshold,
    });
  }
});

// Initialize search state
clearSearchState();

/**
 * JS codes for Identity-2 page
 */
/**
 * Enhanced Identity 2 functionality with prediction and torso extraction
 */

// Identity 2 variables
let referenceFile = null;
let galleryFiles = [];
let identity2Modal = null;
let referencePrediction = null;
let originalReferencePrediction = null;

// Initialize Identity 2 functionality
function initializeIdentity2() {
  if (!identity2Modal) {
    createIdentity2Modal();
  }

  createPreviewContainers();
}

function createPreviewContainers() {
  const uploadSection = document.querySelector(".identity2-upload-section");
  if (!uploadSection) return;

  uploadSection.innerHTML = `
    <div class="upload-group">
      <label for="id2-ref-img">Reference Image:</label>
      <div class="file-input-container">
        <button type="button" class="file-input-styled" onclick="document.getElementById('id2-ref-img').click()">
          📸 Choose Reference Image
        </button>
        <input type="file" id="id2-ref-img" class="file-input-hidden" accept="image/*">
      </div>
      <div id="reference-preview-container" class="image-previews"></div>
      
      <!-- Reference Processing Section -->
      <div id="reference-process-section" style="display: none;">
        <button id="id2-process-ref" type="button" class="btn-process">
          🔍 Process Reference
        </button>
        <div id="ref-classification-result" class="result-display"></div>
        
        <!-- Prediction Modification Section -->
        <div id="ref-modify-prediction-section" class="modify-prediction-section" style="display: none;">
          <button id="ref-modify-prediction-btn" type="button" class="btn-modify">✏️ Change Prediction</button>
        </div>

        <!-- Prediction Editor -->
        <div id="ref-prediction-editor" class="prediction-editor" style="display: none;">
          <h4>Change Reference Prediction</h4>
          <div class="prediction-options">
            <label class="prediction-option">
              <input type="radio" name="ref-prediction" value="left" id="ref-pred-left">
              <span class="option-text">Left</span>
            </label>
            <label class="prediction-option">
              <input type="radio" name="ref-prediction" value="right" id="ref-pred-right">
              <span class="option-text">Right</span>
            </label>
          </div>
          <div class="prediction-actions">
            <button id="ref-confirm-prediction" type="button" class="btn-confirm">Apply Changes</button>
            <button id="ref-cancel-prediction" type="button" class="btn-cancel">Cancel</button>
          </div>
        </div>
      </div>
    </div>

    <div class="upload-group">
      <label for="id2-gallery-imgs">Gallery Images:</label>
      <div class="file-input-container">
        <button type="button" class="file-input-styled" onclick="document.getElementById('id2-gallery-imgs').click()">
          🖼️ Choose Gallery Images
        </button>
        <input type="file" id="id2-gallery-imgs" class="file-input-hidden" accept="image/*" multiple>
      </div>
      <div id="gallery-preview-container" class="image-previews"></div>
    </div>

    <div class="upload-group">
      <div class="threshold-group">
        <label for="id2-threshold">Score Threshold:</label>
        <input type="number" id="id2-threshold" class="threshold-input" value="15" min="1" max="100">
      </div>
    </div>

    <button id="id2-analyze" type="button" class="analyze-btn">
      🔍 Analyze with Torso Extraction
    </button>
  `;

  attachEventListeners();
}

function attachEventListeners() {
  setTimeout(() => {
    const refInput = document.getElementById("id2-ref-img");
    const galleryInput = document.getElementById("id2-gallery-imgs");
    const analyzeBtn = document.getElementById("id2-analyze");
    const processRefBtn = document.getElementById("id2-process-ref");
    const modifyPredBtn = document.getElementById("ref-modify-prediction-btn");
    const confirmPredBtn = document.getElementById("ref-confirm-prediction");
    const cancelPredBtn = document.getElementById("ref-cancel-prediction");

    refInput?.addEventListener("change", handleReferenceUpload);
    galleryInput?.addEventListener("change", handleGalleryUpload);
    analyzeBtn?.addEventListener("click", handleAnalyzeWithTorso);
    processRefBtn?.addEventListener("click", processReferenceImage);
    modifyPredBtn?.addEventListener("click", showReferencePredictionEditor);
    confirmPredBtn?.addEventListener("click", confirmReferencePrediction);
    cancelPredBtn?.addEventListener("click", cancelReferencePrediction);
  }, 100);
}

function handleReferenceUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  referenceFile = file;
  referencePrediction = null;
  originalReferencePrediction = null;
  displayReferencePreview(file);

  // Show process section
  const processSection = document.getElementById("reference-process-section");
  if (processSection) {
    processSection.style.display = "block";
  }

  // Hide prediction modification sections
  hideReferencePredictionSections();
}

function displayReferencePreview(file) {
  const container = document.getElementById("reference-preview-container");
  if (!container) return;

  const url = URL.createObjectURL(file);

  container.innerHTML = `
    <div class="image-preview reference-preview">
      <img src="${url}" alt="Reference Image" class="preview-img" onclick="openIdentity2Modal('${url}', '${file.name}')">
      <button class="remove-preview-btn" onclick="removeReferenceImage()">×</button>
      <div class="preview-filename">${file.name}</div>
    </div>
  `;
}

async function processReferenceImage() {
  if (!referenceFile) {
    alert("Please upload a reference image first");
    return;
  }

  const processBtn = document.getElementById("id2-process-ref");
  const resultDiv = document.getElementById("ref-classification-result");

  processBtn.disabled = true;
  processBtn.innerHTML =
    '<span class="loading"><span class="spinner"></span>Processing...</span>';
  resultDiv.innerHTML = "";
  resultDiv.className = "result-display";

  try {
    const formData = new FormData();
    formData.append("file", referenceFile);

    const response = await fetch("/predict/", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.error || "Classification failed");
    }

    referencePrediction = result.prediction;
    originalReferencePrediction = result.prediction;

    showReferenceClassificationResult(result.prediction);
  } catch (error) {
    showReferenceClassificationResult(`Error: ${error.message}`, true);
  } finally {
    processBtn.disabled = false;
    processBtn.textContent = "🔍 Process Reference";
  }
}

function showReferenceClassificationResult(prediction, isError = false) {
  const resultDiv = document.getElementById("ref-classification-result");
  const modifySection = document.getElementById(
    "ref-modify-prediction-section"
  );

  resultDiv.className = `result-display ${isError ? "error" : "success"}`;

  if (isError) {
    resultDiv.textContent = prediction;
    modifySection.style.display = "none";
  } else {
    const status =
      originalReferencePrediction && originalReferencePrediction !== prediction
        ? " (Modified)"
        : "";
    resultDiv.textContent = `Reference Classification: ${prediction.toUpperCase()}${status}`;
    modifySection.style.display = "block";
  }
}

function showReferencePredictionEditor() {
  const editor = document.getElementById("ref-prediction-editor");
  const leftRadio = document.getElementById("ref-pred-left");
  const rightRadio = document.getElementById("ref-pred-right");

  editor.style.display = "block";

  if (referencePrediction === "left") {
    leftRadio.checked = true;
  } else {
    rightRadio.checked = true;
  }
}

function confirmReferencePrediction() {
  const selectedPrediction = document.querySelector(
    'input[name="ref-prediction"]:checked'
  ).value;
  referencePrediction = selectedPrediction;
  showReferenceClassificationResult(selectedPrediction);
  hideReferencePredictionEditor();
}

function cancelReferencePrediction() {
  hideReferencePredictionEditor();
}

function hideReferencePredictionEditor() {
  const editor = document.getElementById("ref-prediction-editor");
  editor.style.display = "none";
}

function hideReferencePredictionSections() {
  const modifySection = document.getElementById(
    "ref-modify-prediction-section"
  );
  const editor = document.getElementById("ref-prediction-editor");
  const resultDiv = document.getElementById("ref-classification-result");

  if (modifySection) modifySection.style.display = "none";
  if (editor) editor.style.display = "none";
  if (resultDiv) {
    resultDiv.innerHTML = "";
    resultDiv.className = "result-display";
  }
}

function handleGalleryUpload(event) {
  const files = Array.from(event.target.files);
  if (files.length === 0) return;

  galleryFiles = [...galleryFiles, ...files];
  displayGalleryPreviews();
}

function displayGalleryPreviews() {
  const container = document.getElementById("gallery-preview-container");
  if (!container) return;

  if (galleryFiles.length === 0) {
    container.innerHTML =
      '<div class="empty-previews">No gallery images selected</div>';
    return;
  }

  container.innerHTML = galleryFiles
    .map((file, index) => {
      const url = URL.createObjectURL(file);
      return `
      <div class="image-preview" data-index="${index}">
        <img src="${url}" alt="${file.name}" class="preview-img" onclick="openIdentity2Modal('${url}', '${file.name}')">
        <button class="remove-preview-btn" onclick="removeGalleryImage(${index})">×</button>
        <div class="preview-filename">${file.name}</div>
      </div>
    `;
    })
    .join("");
}

function removeReferenceImage() {
  referenceFile = null;
  referencePrediction = null;
  originalReferencePrediction = null;

  const container = document.getElementById("reference-preview-container");
  const input = document.getElementById("id2-ref-img");
  const processSection = document.getElementById("reference-process-section");

  if (container) container.innerHTML = "";
  if (input) input.value = "";
  if (processSection) processSection.style.display = "none";

  hideReferencePredictionSections();
}

function removeGalleryImage(index) {
  galleryFiles.splice(index, 1);
  displayGalleryPreviews();

  const input = document.getElementById("id2-gallery-imgs");
  if (input) {
    const dt = new DataTransfer();
    galleryFiles.forEach((file) => dt.items.add(file));
    input.files = dt.files;
  }
}

// Enhanced analyze function with torso extraction
async function handleAnalyzeWithTorso() {
  const analyzeBtn = document.getElementById("id2-analyze");
  const thresholdInput = document.getElementById("id2-threshold");
  const resultsContainer = document.getElementById("id2-results");

  // Validation
  if (!referenceFile) {
    alert("Please upload a reference image");
    return;
  }

  if (!referencePrediction) {
    alert("Please process the reference image first to get its classification");
    return;
  }

  if (galleryFiles.length === 0) {
    alert("Please upload at least one gallery image");
    return;
  }

  // Show loading state
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = `
    <div class="analyze-loading">
      <div class="analyze-spinner"></div>
      Extracting torsos and analyzing...
    </div>
  `;

  resultsContainer.innerHTML = `
    <div class="results-header">
      <h3>Processing Images with Torso Extraction...</h3>
      <div class="analyze-loading" style="justify-content: center; margin: 20px 0;">
        <div class="analyze-spinner"></div>
        <span>Step 1: Extracting reference torso...</span>
      </div>
    </div>
  `;

  try {
    // Step 1: Extract torso from reference image
    updateAnalysisStatus(resultsContainer, "Extracting reference torso...");
    const referenceTorosoBlob = await extractTorsoFromImage(referenceFile);
    if (!referenceTorosoBlob) {
      throw new Error("Failed to extract torso from reference image");
    }

    // Step 2: Extract torsos from gallery images
    // updateAnalysisStatus(resultsContainer, "Extracting gallery torsos...");

    const galleryTorsos = [];

    for (let i = 0; i < galleryFiles.length; i++) {
      updateAnalysisStatus(
        resultsContainer,
        `Processing gallery image ${i + 1}/${galleryFiles.length}...`
      );

      // Skipping torso extraction
      //
      // galleryTorsos.push({
      //       originalFile: galleryFiles[i],
      //       torsoBlob: galleryFiles[i],
      //       filename: galleryFiles[i].name
      // });

      // Torso extraction
      try {
        const torsoBlob = await extractTorsoFromImage(galleryFiles[i]);
        if (torsoBlob) {
          galleryTorsos.push({
            originalFile: galleryFiles[i],
            torsoBlob: torsoBlob,
            filename: galleryFiles[i].name,
          });
        } else {
          console.warn(`Failed to extract torso from ${galleryFiles[i].name}`);
        }
      } catch (error) {
        console.warn(
          `Error extracting torso from ${galleryFiles[i].name}:`,
          error
        );
      }
    }

    if (galleryTorsos.length === 0) {
      throw new Error("Failed to extract torsos from any gallery images");
    }

    // Step 3: Perform identity comparison using torsos
    updateAnalysisStatus(resultsContainer, "Comparing torso features...");

    const formData = new FormData();
    formData.append("reference", referenceTorosoBlob, "reference_torso.jpg");

    galleryTorsos.forEach((item, index) => {
      formData.append("gallery", item.torsoBlob, item.filename);
    });

    formData.append("threshold", thresholdInput.value || "15");

    const response = await fetch("/identity2", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`Server error: ${response.statusText}`);
    }

    const data = await response.json();

    // Add original filename information to results
    data.results = data.results.map((result, index) => ({
      ...result,
      original_gallery_name:
        galleryTorsos[index]?.filename || result.gallery_name,
    }));

    displayIdentity2Results(data, referencePrediction);
  } catch (error) {
    console.error("Analysis failed:", error);
    resultsContainer.innerHTML = `
      <div class="results-header">
        <h3 style="color: #dc2626;">Analysis Failed</h3>
        <p style="color: #6b7280; text-align: center;">${error.message}</p>
      </div>
    `;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerHTML = "🔍 Analyze with Torso Extraction";
  }
}

function updateAnalysisStatus(container, message) {
  container.innerHTML = `
    <div class="results-header">
      <h3>Processing Images with Torso Extraction...</h3>
      <div class="analyze-loading" style="justify-content: center; margin: 20px 0;">
        <div class="analyze-spinner"></div>
        <span>${message}</span>
      </div>
    </div>
  `;
}

// Function to extract torso from an image using the /torso/ endpoint
async function extractTorsoFromImage(imageFile) {
  try {
    const formData = new FormData();
    formData.append("file", imageFile);

    const response = await fetch("/torso/", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Torso extraction failed: ${errorText}`);
    }

    return await response.blob();
  } catch (error) {
    console.error("Error extracting torso:", error);
    return null;
  }
}

function displayIdentity2Results(data, referencePrediction) {
  const resultsContainer = document.getElementById("id2-results");
  resultsContainer.style.display = "block";

  if (!data.results || data.results.length === 0) {
    resultsContainer.innerHTML = `
      <div class="results-header">
        <h3>No Results</h3>
        <p style="color: #6b7280; text-align: center;">No comparison results available.</p>
      </div>
    `;
    return;
  }

  const { results, threshold } = data;
  const matches = results.filter((r) => r.is_same);
  const nonMatches = results.filter((r) => !r.is_same);

  const resultsHTML = `
    <div class="results-header">
      <h3>Torso-Based Analysis Results</h3>
      <div class="results-summary">
        <div class="summary-badge">📊 Threshold: ${threshold}</div>
        <div class="summary-badge">🖼️ Total Images: ${results.length}</div>
        <div class="summary-badge">✅ Matches: ${matches.length}</div>
        <div class="summary-badge">❌ Different: ${nonMatches.length}</div>
        <div class="summary-badge">🎯 Reference: ${referencePrediction.toUpperCase()}</div>
      </div>
    </div>
    
    <div class="results-content">
      ${results
        .map(
          (result) => `
        <div class="match-result">
          <h3>
            ${result.original_gallery_name || result.gallery_name}
            <span class="match-status-badge ${
              result.is_same ? "match-positive" : "match-negative"
            }">
              ${result.is_same ? "✅ SAME TIGER" : "❌ DIFFERENT TIGER"}
            </span>
            <span class="match-status-badge" style="background: #ddd6fe; color: #7c3aed;">
              Score: ${result.inliers}
            </span>
            <span class="match-status-badge" style="background: #f0f9ff; color: #0369a1;">
              Features: ${result.features}
            </span>
          </h3>
          <img 
            src="data:image/png;base64,${result.match_image_b64}" 
            alt="Torso match visualization for ${
              result.original_gallery_name || result.gallery_name
            }"
            onclick="openIdentity2Modal('data:image/png;base64,${
              result.match_image_b64
            }', 'Torso Match: ${
            result.original_gallery_name || result.gallery_name
          }')"
            class="id2-results-img"
          />
          <p style="font-size: 0.9rem; color: #6b7280; margin-top: 8px;">
            This comparison was performed on extracted torso regions for more accurate tiger identification.
          </p>
        </div>
      `
        )
        .join("")}
    </div>
  `;

  resultsContainer.innerHTML = resultsHTML;
}

function createIdentity2Modal() {
  const modalHTML = `
    <div id="identity2-modal" class="identity2-modal">
      <span class="identity2-modal-close" onclick="closeIdentity2Modal()">&times;</span>
      <div class="identity2-modal-content">
        <img id="identity2-modal-img" class="identity2-modal-image" alt="Preview">
        <div id="identity2-modal-caption" class="identity2-modal-caption"></div>
      </div>
    </div>
  `;

  document.body.insertAdjacentHTML("beforeend", modalHTML);
  identity2Modal = document.getElementById("identity2-modal");

  identity2Modal.addEventListener("click", function (e) {
    if (e.target === identity2Modal) {
      closeIdentity2Modal();
    }
  });

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && identity2Modal.style.display === "block") {
      closeIdentity2Modal();
    }
  });
}

function openIdentity2Modal(imageSrc, caption) {
  if (!identity2Modal) createIdentity2Modal();

  const modalImg = document.getElementById("identity2-modal-img");
  const modalCaption = document.getElementById("identity2-modal-caption");

  modalImg.src = imageSrc;
  modalCaption.textContent = caption;
  identity2Modal.style.display = "block";
  document.body.style.overflow = "hidden";
}

function closeIdentity2Modal() {
  if (identity2Modal) {
    identity2Modal.style.display = "none";
    document.body.style.overflow = "auto";
  }
}

// Make functions globally available
window.openIdentity2Modal = openIdentity2Modal;
window.closeIdentity2Modal = closeIdentity2Modal;
window.removeReferenceImage = removeReferenceImage;
window.removeGalleryImage = removeGalleryImage;

// Initialize on page load and tab click
document.addEventListener("DOMContentLoaded", function () {
  setTimeout(initializeIdentity2, 500);
});

document
  .getElementById("tab-identity2")
  ?.addEventListener("click", function () {
    setTimeout(initializeIdentity2, 100);
  });
