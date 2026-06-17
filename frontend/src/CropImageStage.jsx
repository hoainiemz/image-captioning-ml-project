import { useEffect, useRef, useState } from "react";
import { Image as ImageIcon } from "lucide-react";

function clamp01(x) {
  return Math.max(0, Math.min(1, Number(x) || 0));
}

function getHeatColor(value) {
  const v = clamp01(value);

  const stops = [
    [0.0, [0, 0, 255]],
    [0.35, [0, 255, 255]],
    [0.65, [255, 255, 0]],
    [1.0, [255, 0, 0]],
  ];

  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, c0] = stops[i];
    const [p1, c1] = stops[i + 1];

    if (v >= p0 && v <= p1) {
      const t = (v - p0) / Math.max(p1 - p0, 1e-8);
      return [
        Math.round(c0[0] + t * (c1[0] - c0[0])),
        Math.round(c0[1] + t * (c1[1] - c0[1])),
        Math.round(c0[2] + t * (c1[2] - c0[2])),
      ];
    }
  }

  return [255, 0, 0];
}

export default function CropImageStage_v2({
  imageUrl,
  activeToken,
  onCropBoxChange,
}) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const dragRef = useRef(null);
  const imageObjRef = useRef(null);

  const [naturalSize, setNaturalSize] = useState(null);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [zoom, setZoom] = useState(1);
  const [layout, setLayout] = useState(null);

  function calculateLayout(nextPan = pan, nextZoom = zoom) {
    const wrap = wrapRef.current;
    if (!wrap || !naturalSize) return null;

    const rect = wrap.getBoundingClientRect();
    const stageW = rect.width;
    const stageH = rect.height;

    if (stageW <= 0 || stageH <= 0) return null;

    // Khung crop vuông, chính là vùng sẽ được gửi vào model
    const cropSize = Math.min(stageW * 0.72, stageH * 0.78, 560);

    const baseScale = cropSize / Math.min(naturalSize.width, naturalSize.height);
    const scale = baseScale * nextZoom;

    const imageW = naturalSize.width * scale;
    const imageH = naturalSize.height * scale;

    // Giới hạn pan để crop frame luôn nằm trong ảnh
    const maxPanX = Math.max(0, (imageW - cropSize) / 2);
    const maxPanY = Math.max(0, (imageH - cropSize) / 2);

    const clampedPan = {
      x: Math.max(-maxPanX, Math.min(maxPanX, nextPan.x)),
      y: Math.max(-maxPanY, Math.min(maxPanY, nextPan.y)),
    };

    const cx = stageW / 2;
    const cy = stageH / 2;

    const imageRect = {
      x: cx - imageW / 2 + clampedPan.x,
      y: cy - imageH / 2 + clampedPan.y,
      width: imageW,
      height: imageH,
    };

    const cropRect = {
      x: cx - cropSize / 2,
      y: cy - cropSize / 2,
      width: cropSize,
      height: cropSize,
    };

    // Map crop frame (trên stage) về tọa độ ảnh gốc
    const cropBox = {
      x1: ((cropRect.x - imageRect.x) / imageRect.width) * naturalSize.width,
      y1: ((cropRect.y - imageRect.y) / imageRect.height) * naturalSize.height,
      x2:
        ((cropRect.x + cropRect.width - imageRect.x) / imageRect.width) *
        naturalSize.width,
      y2:
        ((cropRect.y + cropRect.height - imageRect.y) / imageRect.height) *
        naturalSize.height,
    };

    return {
      stageW,
      stageH,
      cropSize,
      imageRect,
      cropRect,
      cropBox,
      pan: clampedPan,
      zoom: nextZoom,
    };
  }

  function draw(nextLayout = layout) {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    const img = imageObjRef.current;

    if (!canvas || !ctx || !nextLayout || !img) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();

    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const { imageRect, cropRect } = nextLayout;

    // 1) Vẽ toàn bộ ảnh
    ctx.save();
    ctx.drawImage(
      img,
      imageRect.x,
      imageRect.y,
      imageRect.width,
      imageRect.height
    );
    ctx.restore();

    // 2) Làm tối phần ngoài crop frame, giữ nguyên phần trong crop
    ctx.save();
    ctx.fillStyle = "rgba(0, 0, 0, 0.84)";

    // top
    ctx.fillRect(0, 0, rect.width, cropRect.y);

    // bottom
    ctx.fillRect(
      0,
      cropRect.y + cropRect.height,
      rect.width,
      rect.height - (cropRect.y + cropRect.height)
    );

    // left
    ctx.fillRect(0, cropRect.y, cropRect.x, cropRect.height);

    // right
    ctx.fillRect(
      cropRect.x + cropRect.width,
      cropRect.y,
      rect.width - (cropRect.x + cropRect.width),
      cropRect.height
    );

    ctx.restore();
    // Slightly darken inside crop so heatmap becomes more visible,
    // but still keep the image readable.
    ctx.save();
    ctx.fillStyle = "rgba(0, 0, 0, 0.14)";
    ctx.fillRect(cropRect.x, cropRect.y, cropRect.width, cropRect.height);
    ctx.restore();

    // 3) Vẽ heatmap mượt bên trong crop, nhưng alpha thấp để vẫn nhìn rõ ảnh
    const values = activeToken?.attention?.values;

    if (values && Array.isArray(values) && values.length > 0) {
      const rows = values.length;
      const cols = Array.isArray(values[0]) ? values[0].length : 0;

      if (rows && cols) {
        const lowCanvas = document.createElement("canvas");
        lowCanvas.width = cols;
        lowCanvas.height = rows;

        const lowCtx = lowCanvas.getContext("2d");
        const imageData = lowCtx.createImageData(cols, rows);

        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const raw = clamp01(values[r][c]);

            // Gamma correction: make medium attention values more visible.
            const v = Math.pow(raw, 0.65);

            const [red, green, blue] = getHeatColor(v);
            const offset = (r * cols + c) * 4;

            imageData.data[offset + 0] = red;
            imageData.data[offset + 1] = green;
            imageData.data[offset + 2] = blue;

            // Giảm alpha để nhìn rõ ảnh bên dưới
            imageData.data[offset + 3] = Math.round(255 * (0.08 + 0.62 * v));
          }
        }

        lowCtx.putImageData(imageData, 0, 0);

        ctx.save();
        ctx.globalAlpha = 0.98;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(
          lowCanvas,
          cropRect.x,
          cropRect.y,
          cropRect.width,
          cropRect.height
        );
        ctx.restore();
      }
    }

    // 4) Vẽ viền crop
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = 2;
    ctx.strokeRect(cropRect.x, cropRect.y, cropRect.width, cropRect.height);
    ctx.restore();

    // 5) Vẽ grid 7x7 mờ
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
    ctx.lineWidth = 1;

    for (let i = 1; i < 7; i++) {
      const x = cropRect.x + (cropRect.width * i) / 7;
      const y = cropRect.y + (cropRect.height * i) / 7;

      ctx.beginPath();
      ctx.moveTo(x, cropRect.y);
      ctx.lineTo(x, cropRect.y + cropRect.height);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cropRect.x, y);
      ctx.lineTo(cropRect.x + cropRect.width, y);
      ctx.stroke();
    }

    ctx.restore();
  }

  function recomputeLayout() {
    const next = calculateLayout();
    if (!next) return;

    setLayout(next);

    if (next.pan.x !== pan.x || next.pan.y !== pan.y) {
      setPan(next.pan);
    }

    onCropBoxChange?.(next.cropBox);
    draw(next);
  }

  useEffect(() => {
    if (!imageUrl) {
      imageObjRef.current = null;
      setNaturalSize(null);
      setLayout(null);
      return;
    }

    const img = new Image();
    img.onload = () => {
      imageObjRef.current = img;
      setNaturalSize({
        width: img.naturalWidth,
        height: img.naturalHeight,
      });
      setPan({ x: 0, y: 0 });
      setZoom(1);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  useEffect(() => {
    recomputeLayout();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [naturalSize, pan, zoom, activeToken]);

  useEffect(() => {
    const onResize = () => recomputeLayout();
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [naturalSize, pan, zoom, activeToken]);

  function handlePointerDown(event) {
    if (!layout) return;

    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      startPan: { ...pan },
    };

    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function handlePointerMove(event) {
    const drag = dragRef.current;
    if (!drag) return;

    const dx = event.clientX - drag.startX;
    const dy = event.clientY - drag.startY;

    const nextPan = {
      x: drag.startPan.x + dx,
      y: drag.startPan.y + dy,
    };

    const nextLayout = calculateLayout(nextPan, zoom);
    if (!nextLayout) return;

    setPan(nextLayout.pan);
  }

  function handlePointerUp(event) {
    if (dragRef.current) {
      event.currentTarget.releasePointerCapture?.(dragRef.current.pointerId);
    }
    dragRef.current = null;
  }

  function handleZoomChange(event) {
    const nextZoom = Number(event.target.value);
    const nextLayout = calculateLayout(pan, nextZoom);

    setZoom(nextZoom);

    if (nextLayout) {
      setPan(nextLayout.pan);
    }
  }

  if (!imageUrl) {
    return (
      <div className="emptyImage">
        <ImageIcon size={42} />
        <p>Chưa có ảnh. Hãy upload một ảnh để bắt đầu.</p>
      </div>
    );
  }

  return (
    <div
      ref={wrapRef}
      className="cropStage"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    >
      <canvas ref={canvasRef} className="cropCanvas" />

      <div className="cropHint">Drag image to choose model crop</div>

      <div
        className="zoomControl"
        onPointerDown={(e) => e.stopPropagation()}
        onPointerMove={(e) => e.stopPropagation()}
      >
        <span>Zoom</span>
        <input
          type="range"
          min="1"
          max="2.5"
          step="0.05"
          value={zoom}
          onChange={handleZoomChange}
        />
        <strong>{zoom.toFixed(2)}×</strong>
      </div>
    </div>
  );
}