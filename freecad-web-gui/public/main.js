function setStatus(text) {
  document.getElementById("statusText").textContent = text;
}

function nowText() {
  return new Date().toLocaleTimeString();
}

function appendLog(stage, message, extra) {
  const lines = [`[${nowText()}] [${stage}] ${message}`];
  if (extra !== undefined) {
    lines.push(typeof extra === "string" ? extra : JSON.stringify(extra, null, 2));
  }
  messageLog.textContent += `${messageLog.textContent.endsWith("\n") ? "" : "\n"}${lines.join("\n")}\n`;
  messageLog.scrollTop = messageLog.scrollHeight;
}

function renderLogs(result, request) {
  messageLog.textContent = "# Message flow\n";
  appendLog("frontend", "Request prepared", request);

  for (const entry of result.server_logs || []) {
    appendLog(entry.stage || "server", entry.message || "server message", entry.extra);
  }
  for (const entry of result.logs || []) {
    appendLog(entry.stage || "bridge", entry.message || "bridge message", entry.extra);
  }
  if (result.bridge_stderr) {
    appendLog("bridge", "stderr", result.bridge_stderr);
  }
  if (result.error) {
    appendLog("frontend", "Request failed", { error: result.error });
  } else {
    appendLog("frontend", "Request completed", { mode: result.mode, ok: result.ok });
  }
}

function buildRequest() {
  return {
    prompt: promptInput.value.trim(),
    options: {
      docName: "PromptGeneratedBeam",
      nonlinear: document.getElementById("nonlinearToggle").checked,
      fineMesh: document.getElementById("fineMeshToggle").checked,
      includeScreenshot: true
    }
  };
}

function buildRunRequest() {
  return {
    action: "run_replay",
    prompt: promptInput.value.trim(),
    code: codeOutput.textContent,
    options: {
      docName: "PromptGeneratedBeam",
      nonlinear: document.getElementById("nonlinearToggle").checked,
      fineMesh: document.getElementById("fineMeshToggle").checked,
      includeScreenshot: true
    }
  };
}

function updatePreview(base64Data) {
  const image = document.getElementById("previewImage");
  if (!base64Data) {
    image.classList.add("hidden");
    image.removeAttribute("src");
    return;
  }
  image.src = `data:image/png;base64,${base64Data}`;
  image.classList.remove("hidden");
}

async function runFreecadMcp() {
  const request = {
    ...buildRequest(),
    action: "generate_only"
  };
  if (!request.prompt) {
    setStatus("Prompt is empty.");
    return;
  }

  setStatus("Generating FreeCAD Python...");
  appendLog("frontend", "Sending generate_only request to /api/freecad-mcp/run");
  generateBtn.disabled = true;

  try {
    const response = await fetch("/api/freecad-mcp/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request)
    });

    const result = await response.json();
    renderLogs(result, request);
    codeOutput.textContent = result.replay_code || "# No replay code returned.";

    if (!response.ok || !result.ok) {
      setStatus(result.error || "freecad-mcp request failed.");
      return;
    }

    const summary = result.note || "FreeCAD Python generated.";
    setStatus(summary);
  } catch (error) {
    codeOutput.textContent = "# Request failed before replay code could be returned.";
    appendLog("frontend", "Fetch threw exception", { error: error.message });
    setStatus(`Request failed: ${error.message}`);
  } finally {
    generateBtn.disabled = false;
  }
}

async function runFemThroughMcp() {
  const request = buildRunRequest();
  if (!request.code || request.code.startsWith("# Generated FreeCAD Python")) {
    setStatus("No generated Python code to run.");
    return;
  }

  setStatus("Running FEM in FreeCAD through MCP...");
  appendLog("frontend", "Sending run_replay request to /api/freecad-mcp/run");
  runFemBtn.disabled = true;

  try {
    const response = await fetch("/api/freecad-mcp/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request)
    });

    const result = await response.json();
    renderLogs(result, request);
    codeOutput.textContent = result.replay_code || request.code;
    updatePreview(result.screenshot_base64 || null);

    if (!response.ok || !result.ok) {
      setStatus(result.error || "RUN FEM failed.");
      return;
    }

    const summary = result.payload?.summary || result.note || "RUN FEM completed.";
    setStatus(summary);
  } catch (error) {
    updatePreview(null);
    appendLog("frontend", "RUN FEM fetch threw exception", { error: error.message });
    setStatus(`RUN FEM failed: ${error.message}`);
  } finally {
    runFemBtn.disabled = false;
  }
}

const promptInput = document.getElementById("promptInput");
const codeOutput = document.getElementById("codeOutput").querySelector("code");
const messageLog = document.getElementById("messageLog");
const generateBtn = document.getElementById("generateBtn");
const runFemBtn = document.getElementById("runFemBtn");
const examplePrompt = "1m长，直径0.01m圆杆，左端固定，右端受10N垂直于杆件的力，材料为普通钢材，考虑非线性几何变形";

generateBtn.addEventListener("click", runFreecadMcp);
runFemBtn.addEventListener("click", runFemThroughMcp);

document.getElementById("exampleBtn").addEventListener("click", () => {
  promptInput.value = examplePrompt;
  setStatus("Example prompt loaded.");
});
