import { useEffect, useMemo, useState } from "react";
import { Upload, Loader2, Image as ImageIcon } from "lucide-react";
import CropImageStage from "./CropImageStage.jsx";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";

const DEFAULT_OPTIONS = {
  model_id: "adaptive_attention_coco",
  top_k: 10,
  beam_width: 1,
  max_new_tokens: 30,
};

function clamp01(x) {
  return Math.max(0, Math.min(1, Number(x) || 0));
}

function formatPercent(x) {
  if (x === null || x === undefined || Number.isNaN(Number(x))) return "-";
  return `${(Number(x) * 100).toFixed(1)}%`;
}

function formatProb(x) {
  if (x === null || x === undefined || Number.isNaN(Number(x))) return "-";
  return `${(Number(x) * 100).toFixed(2)}%`;
}

function getAuxSignal(activeToken) {
  if (!activeToken?.aux_signal?.bars?.length) return null;
  return activeToken.aux_signal;
}

export default function App() {
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState(DEFAULT_OPTIONS.model_id);

  const [topK, setTopK] = useState(DEFAULT_OPTIONS.top_k);
  const [beamWidth, setBeamWidth] = useState(DEFAULT_OPTIONS.beam_width);
  const [maxNewTokens, setMaxNewTokens] = useState(DEFAULT_OPTIONS.max_new_tokens);

  const [imageFile, setImageFile] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [cropBox, setCropBox] = useState(null);

  const [result, setResult] = useState(null);
  const [activeIndex, setActiveIndex] = useState(0);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const activeToken = useMemo(() => {
    if (!result?.tokens?.length) return null;
    return result.tokens[Math.min(activeIndex, result.tokens.length - 1)];
  }, [result, activeIndex]);

  const auxSignal = useMemo(() => getAuxSignal(activeToken), [activeToken]);

  useEffect(() => {
    fetch(`${API_BASE}/models`)
      .then((res) => res.json())
      .then((data) => {
        const items = data.models || [];
        setModels(items);

        if (items.length > 0 && !items.some((m) => m.model_id === modelId)) {
          setModelId(items[0].model_id);
        }
      })
      .catch(() => {
        // Keep default model id. Backend may still be starting.
      });
  }, []);

  function handleImageChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    if (imageUrl) {
      URL.revokeObjectURL(imageUrl);
    }

    const url = URL.createObjectURL(file);

    setImageFile(file);
    setImageUrl(url);
    setCropBox(null);

    setResult(null);
    setActiveIndex(0);
    setError("");
  }

  async function runInference() {
    if (!imageFile) {
      setError("Bạn cần chọn ảnh trước.");
      return;
    }

    if (!cropBox) {
      setError("Crop box chưa sẵn sàng. Hãy đợi ảnh hiện lên rồi bấm Generate lại.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);
    setActiveIndex(0);

    const form = new FormData();
    form.append("image", imageFile);
    form.append("model_id", modelId);
    form.append("top_k", String(topK));
    form.append("beam_width", String(beamWidth));
    form.append("max_new_tokens", String(maxNewTokens));

    form.append("crop_x1", String(cropBox.x1));
    form.append("crop_y1", String(cropBox.y1));
    form.append("crop_x2", String(cropBox.x2));
    form.append("crop_y2", String(cropBox.y2));

    try {
      const res = await fetch(`${API_BASE}/caption-xai`, {
        method: "POST",
        body: form,
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data?.detail || "Inference failed.");
      }

      setResult(data);
      setActiveIndex(0);
    } catch (err) {
      setError(String(err.message || err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brandIcon">
            <ImageIcon size={20} />
          </div>
          <div>
            <div className="brandTitle">Image Captioning</div>
          </div>
        </div>

        <div className="controls">
          <label className="controlGroup">
            <span>Model</span>
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.length === 0 ? (
                <option value="adaptive_attention_coco">adaptive_attention_coco</option>
              ) : (
                models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.display_name || m.model_id}
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="controlGroup small">
            <span>Top-k</span>
            <input
              type="number"
              min="1"
              max="50"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
            />
          </label>

          <label className="controlGroup small">
            <span>Beam</span>
            <input
              type="number"
              min="1"
              max="10"
              value={beamWidth}
              onChange={(e) => setBeamWidth(Number(e.target.value))}
            />
          </label>

          <label className="controlGroup small">
            <span>Max len</span>
            <input
              type="number"
              min="1"
              max="80"
              value={maxNewTokens}
              onChange={(e) => setMaxNewTokens(Number(e.target.value))}
            />
          </label>

          <label className="uploadButton">
            <Upload size={17} />
            <span>Upload image</span>
            <input type="file" accept="image/*" onChange={handleImageChange} />
          </label>

          <button className="runButton" onClick={runInference} disabled={loading || !imageFile}>
            {loading ? <Loader2 className="spin" size={17} /> : null}
            {loading ? "Running..." : "Generate"}
          </button>
        </div>
      </header>

      <main className="workspace">
        <section className="imagePanel">
          <div className="panelHeader">
            <div>
              <h2>Image + attention</h2>
              <p>Kéo ảnh để chọn đúng vùng crop model nhìn; heatmap sẽ trùng với vùng sáng.</p>
            </div>
          </div>

          <div className="imageStage">
            <CropImageStage
              imageUrl={imageUrl}
              activeToken={activeToken}
              onCropBoxChange={setCropBox}
            />
          </div>

          <div className="heatmapInfo">
            {activeToken?.attention ? (
              <>
                <span>Active token:</span>
                <strong>{activeToken.token}</strong>
                <span>Grid:</span>
                <strong>{activeToken.attention.grid_size?.join("×") || "-"}</strong>
              </>
            ) : (
              <>
                <span>Tip:</span>
                <strong>Upload ảnh, kéo crop, bấm Generate, rồi hover token.</strong>
              </>
            )}
          </div>
        </section>

        <aside className="sidePanel">
          <section className="card">
            <div className="cardHeader">
              <h2>Generated caption</h2>
              {result?.tokens?.length ? (
                <span className="badge">{result.tokens.length} tokens</span>
              ) : null}
            </div>

            {error ? <div className="errorBox">{error}</div> : null}

            {result?.warnings?.length ? (
              <div className="warningBox">
                {result.warnings.map((item, idx) => (
                  <div key={idx}>{item}</div>
                ))}
              </div>
            ) : null}

            {result?.caption ? (
              <>
                <p className="captionText">{result.caption}</p>

                <div className="tokenList">
                  {result.tokens.map((step, idx) => (
                    <button
                      key={`${step.index}-${step.token}-${idx}`}
                      className={`tokenChip ${idx === activeIndex ? "active" : ""}`}
                      onMouseEnter={() => setActiveIndex(idx)}
                      onClick={() => setActiveIndex(idx)}
                      title={`prob=${formatProb(step.prob)}`}
                    >
                      {step.token}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <div className="placeholderText">
                Caption sẽ hiện ở đây sau khi chạy model.
              </div>
            )}
          </section>

          {auxSignal ? (
            <section className="card">
              <div className="cardHeader">
                <h2>{auxSignal.title || "Auxiliary Signal"}</h2>
                {auxSignal.kind ? <span className="badge">{auxSignal.kind}</span> : null}
              </div>

              <div className="sentinelBox">
                {auxSignal.bars.map((bar, idx) => {
                  const role = bar.role || `signal-${idx}`;

                  return (
                    <div className="barRow" key={`${bar.label}-${idx}`}>
                      <div className="barLabel">
                        <span>{bar.label}</span>
                        <strong>{formatPercent(bar.value)}</strong>
                      </div>
                      <div className="barTrack">
                        <div
                          className={`barFill ${role}`}
                          style={{
                            width: `${clamp01(bar.value) * 100}%`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}

                {auxSignal.note ? (
                  <p className="signalNote">{auxSignal.note}</p>
                ) : null}
              </div>
            </section>
          ) : null}

          <section className="card topkCard">
            <div className="cardHeader">
              <h2>Top predicted words</h2>
              {activeToken?.topk?.length ? (
                <span className="badge">top {activeToken.topk.length}</span>
              ) : null}
            </div>

            {activeToken?.topk?.length ? (
              <div className="topkList">
                {activeToken.topk.map((item, idx) => (
                  <div className="topkItem" key={`${item.token}-${item.token_id}-${idx}`}>
                    <div className="rank">{idx + 1}</div>
                    <div className="topkWord">{item.token}</div>
                    <div className="topkBar">
                      <div
                        className="topkBarFill"
                        style={{ width: `${clamp01(item.prob) * 100}%` }}
                      />
                    </div>
                    <div className="topkProb">{formatProb(item.prob)}</div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="placeholderText">Top-k sẽ hiện sau khi hover token.</div>
            )}
          </section>
        </aside>
      </main>
    </div>
  );
}