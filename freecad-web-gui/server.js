const http = require("http");
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const ROOT = path.join(__dirname, "public");
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || "127.0.0.1";
const BRIDGE = path.join(__dirname, "backend", "freecad_mcp_bridge.py");
const FREECAD_MCP_DIR = path.join(__dirname, "..", "freecad-mcp");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".ico": "image/x-icon"
};

function nowIso() {
  return new Date().toISOString();
}

function makeLog(stage, message, extra) {
  const entry = { time: nowIso(), stage, message };
  if (extra !== undefined) {
    entry.extra = extra;
  }
  return entry;
}

function send(res, status, data, type) {
  res.writeHead(status, { "Content-Type": type });
  res.end(data);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk.toString("utf8");
      if (body.length > 2 * 1024 * 1024) {
        reject(new Error("Request body too large"));
      }
    });
    req.on("end", () => resolve(body));
    req.on("error", reject);
  });
}

function runBridge(requestPayload) {
  return new Promise((resolve, reject) => {
    const serverLogs = [
      makeLog("server", "Bridge process starting", { promptPreview: (requestPayload.prompt || "").slice(0, 160) })
    ];
    const child = spawn(
      "uv",
      ["run", "--directory", FREECAD_MCP_DIR, "python", BRIDGE],
      {
        cwd: __dirname,
        env: {
          ...process.env,
          UV_CACHE_DIR: path.join(__dirname, ".uv-cache")
        },
        stdio: ["pipe", "pipe", "pipe"],
      }
    );

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString("utf8");
    });

    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString("utf8");
    });

    child.on("error", (error) => {
      serverLogs.push(makeLog("server", "Bridge spawn error", { error: error.message }));
      reject(error);
    });

    child.on("close", (code) => {
      serverLogs.push(makeLog("server", "Bridge process closed", { code }));
      if (!stdout.trim()) {
        const err = new Error(stderr || `Bridge exited with code ${code}`);
        err.serverLogs = serverLogs;
        reject(err);
        return;
      }
      try {
        const result = JSON.parse(stdout);
        result.server_logs = [...serverLogs, makeLog("server", "Bridge response parsed")];
        if (stderr.trim()) {
          result.bridge_stderr = stderr.trim();
          result.server_logs.push(makeLog("server", "Bridge stderr captured", { stderr }));
        }
        resolve(result);
      } catch (error) {
        const err = new Error(`Failed to parse bridge response: ${stderr || stdout}`);
        err.serverLogs = [...serverLogs, makeLog("server", "Bridge response parse failed")];
        reject(err);
      }
    });

    child.stdin.write(JSON.stringify(requestPayload));
    child.stdin.end();
  });
}

const server = http.createServer((req, res) => {
  if (req.method === "POST" && req.url === "/api/freecad-mcp/run") {
    readBody(req)
      .then(async (body) => {
        const payload = JSON.parse(body || "{}");
        console.log(`[${nowIso()}] /api/freecad-mcp/run request`, payload.prompt?.slice(0, 120) || "");
        const result = await runBridge(payload);
        console.log(`[${nowIso()}] /api/freecad-mcp/run response`, result.mode || "unknown", result.ok);
        send(res, result.ok ? 200 : 500, JSON.stringify(result), MIME[".json"]);
      })
      .catch((error) => {
        const serverLogs = error.serverLogs || [makeLog("server", "Unhandled API error", { error: error.message })];
        console.error(`[${nowIso()}] /api/freecad-mcp/run error`, error.message);
        send(res, 500, JSON.stringify({ ok: false, error: error.message, server_logs: serverLogs }), MIME[".json"]);
      });
    return;
  }

  const rawPath = req.url === "/" ? "/index.html" : req.url;
  const safePath = path.normalize(decodeURIComponent(rawPath)).replace(/^(\.\.[/\\])+/, "");
  const filePath = path.join(ROOT, safePath);

  if (!filePath.startsWith(ROOT)) {
    send(res, 403, "Forbidden", "text/plain; charset=utf-8");
    return;
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      send(res, 404, "Not Found", "text/plain; charset=utf-8");
      return;
    }
    send(res, 200, data, MIME[path.extname(filePath)] || "application/octet-stream");
  });
});

server.listen(PORT, HOST, () => {
  console.log(`FreeCAD web GUI running at http://${HOST}:${PORT}`);
});
