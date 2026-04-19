
import os, json, hashlib, numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image
import io, base64, torch, importlib

app = Flask(__name__)
CORS(app)

CKPT_PATH = "checkpoints/demo/model_epoch_5.pkl"
WAVE_LEVEL = 2
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results/audit"
os.makedirs(RESULTS_DIR, exist_ok=True)

print("加载模型...")
from utils.decomposition import DTCWT_Transformer
module = importlib.import_module("model.FADFNet")
model = module.Denoising_Network(img_channels=3, dim=64).to(DEVICE)
ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
state_dict = ckpt["net_model"]
state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
state_dict = {k: v for k, v in state_dict.items() if not k.endswith(("total_ops", "total_params"))}
model.load_state_dict(state_dict)
model.eval()
wt = DTCWT_Transformer(wave_level=WAVE_LEVEL).to(DEVICE).eval()

# 模型权重哈希
with open(CKPT_PATH, "rb") as f:
    MODEL_WEIGHT_HASH = hashlib.sha256(f.read()).hexdigest()

# 推理参数
INFER_PARAMS = {
    "model": "FADFNet",
    "wave_level": WAVE_LEVEL,
    "dim": 64,
    "context": True,
    "input_size": 512,
    "device": str(DEVICE),
    "ckpt_path": CKPT_PATH,
    "model_weight_hash": MODEL_WEIGHT_HASH
}
INFER_PARAMS_HASH = hashlib.sha256(json.dumps(INFER_PARAMS, sort_keys=True).encode()).hexdigest()

print(f"模型加载完成，设备: {DEVICE}")
print(f"模型权重哈希: {MODEL_WEIGHT_HASH[:16]}...")
print(f"推理参数哈希: {INFER_PARAMS_HASH[:16]}...")

def arr_hash(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()

def to_base64(arr):
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def norm(x):
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn) if mx > mn else x

def save_png(arr, path):
    arr_uint8 = (norm(arr) * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(arr_uint8).save(path)

def preprocess(pil_img):
    img = pil_img.convert("L").resize((512, 512))
    arr = np.array(img).astype(np.float32) / 255.0
    arr_3ch = np.stack([arr, arr, arr], axis=0)
    tensor = torch.from_numpy(arr_3ch).unsqueeze(0).to(DEVICE)
    return tensor, arr

def compute_psnr(original, recon):
    mse = float(np.mean((original - recon) ** 2))
    if mse < 1e-10:
        return float("inf")
    return float(20 * np.log10(1.0 / np.sqrt(mse)))

def compute_ssim_simple(img1, img2):
    mu1, mu2 = img1.mean(), img2.mean()
    sigma1 = img1.std()
    sigma2 = img2.std()
    sigma12 = float(np.mean((img1 - mu1) * (img2 - mu2)))
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2*mu1*mu2 + c1) * (2*sigma12 + c2)) / ((mu1**2 + mu2**2 + c1) * (sigma1**2 + sigma2**2 + c2))
    return float(ssim)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "model_weight_hash": MODEL_WEIGHT_HASH[:16] + "...",
        "infer_params_hash": INFER_PARAMS_HASH[:16] + "..."
    })

@app.route("/reconstruct", methods=["POST"])
def reconstruct():
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "没有收到图片"}), 400
        pil_img = Image.open(file.stream)
        input_tensor, input_arr = preprocess(pil_img)

        with torch.no_grad():
            data_low, data_high = wt(input_tensor)
            recon, lf_out, hf_out = model(data_low, data_high, input_tensor)

        step1_low_arr = data_low[0, 0].cpu().numpy()
        step1_high_arr = data_high[0, 0].cpu().numpy()
        step2_low_arr = lf_out[0, 0].cpu().numpy()
        step2_high_arr = hf_out[0, 0].cpu().numpy()
        recon_arr = recon[0, 0].cpu().numpy()

        # 哈希
        h0 = arr_hash(input_arr)
        h1_low = arr_hash(norm(step1_low_arr))
        h1_high = arr_hash(norm(step1_high_arr))
        h2_low = arr_hash(norm(step2_low_arr))
        h2_high = arr_hash(norm(step2_high_arr))
        h3 = arr_hash(norm(recon_arr))

        # 质量指标
        recon_norm = norm(recon_arr)
        psnr = compute_psnr(input_arr, recon_norm)
        ssim = compute_ssim_simple(input_arr, recon_norm)
        rmse = float(np.sqrt(np.mean((input_arr - recon_norm) ** 2)))

        # 每步统计
        step_stats = {
            "input":    {"mean": float(input_arr.mean()), "std": float(input_arr.std()), "min": float(input_arr.min()), "max": float(input_arr.max())},
            "step1_low": {"mean": float(step1_low_arr.mean()), "std": float(step1_low_arr.std()), "min": float(step1_low_arr.min()), "max": float(step1_low_arr.max())},
            "step1_high":{"mean": float(step1_high_arr.mean()), "std": float(step1_high_arr.std()), "min": float(step1_high_arr.min()), "max": float(step1_high_arr.max())},
            "step2_low": {"mean": float(step2_low_arr.mean()), "std": float(step2_low_arr.std()), "min": float(step2_low_arr.min()), "max": float(step2_low_arr.max())},
            "step2_high":{"mean": float(step2_high_arr.mean()), "std": float(step2_high_arr.std()), "min": float(step2_high_arr.min()), "max": float(step2_high_arr.max())},
            "step3_recon":{"mean": float(recon_arr.mean()), "std": float(recon_arr.std()), "min": float(recon_arr.min()), "max": float(recon_arr.max())},
        }

        # 异常检测
        anomalies = []
        if step_stats["step1_low"]["std"] < 0.01:
            anomalies.append({"step": "step1_low", "msg": "低频分量标准差接近0，分解可能退化"})
        if step_stats["step2_low"]["mean"] < 0.05:
            anomalies.append({"step": "step2_low", "msg": "低频专家输出均值异常低，去噪可能过度"})
        if psnr < 20:
            anomalies.append({"step": "step3_recon", "msg": f"PSNR={psnr:.1f}dB，重建质量偏低"})

        record_key = h0[:16]
        record_dir = os.path.join(RESULTS_DIR, record_key)
        os.makedirs(record_dir, exist_ok=True)

        # 保存图片
        save_png(input_arr, os.path.join(record_dir, "original.png"))
        save_png(step1_low_arr, os.path.join(record_dir, "step1_low.png"))
        save_png(step1_high_arr, os.path.join(record_dir, "step1_high.png"))
        save_png(step2_low_arr, os.path.join(record_dir, "step2_low.png"))
        save_png(step2_high_arr, os.path.join(record_dir, "step2_high.png"))
        save_png(recon_arr, os.path.join(record_dir, "step3_recon.png"))

        hashes = {
            "original": h0,
            "step1_low": h1_low,
            "step1_high": h1_high,
            "step2_low": h2_low,
            "step2_high": h2_high,
            "step3_recon": h3,
            "model_version": "FADFNet-demo-v1.0",
            "model_weight_hash": MODEL_WEIGHT_HASH,
            "infer_params_hash": INFER_PARAMS_HASH
        }

        audit_record = {
            "hashes": hashes,
            "infer_params": INFER_PARAMS,
            "step_stats": step_stats,
            "quality_metrics": {"psnr": psnr, "ssim": ssim, "rmse": rmse},
            "anomalies": anomalies,
            "timestamp": datetime.now().isoformat()
        }

        with open(os.path.join(record_dir, "audit.json"), "w") as f:
            json.dump(audit_record, f, indent=2)

        result = {
            "hashes": hashes,
            "record_key": record_key,
            "quality_metrics": {"psnr": round(psnr, 2), "ssim": round(ssim, 4), "rmse": round(rmse, 4)},
            "step_stats": step_stats,
            "anomalies": anomalies,
            "infer_params": INFER_PARAMS,
            "images": {
                "original": to_base64(norm(input_arr)),
                "step1_low": to_base64(norm(step1_low_arr)),
                "step1_high": to_base64(norm(step1_high_arr)),
                "step2_low": to_base64(norm(step2_low_arr)),
                "step2_high": to_base64(norm(step2_high_arr)),
                "step3_recon": to_base64(norm(recon_arr)),
            }
        }
        return jsonify(result)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

@app.route("/verify", methods=["POST"])
def verify():
    try:
        file = request.files.get("image")
        step = request.form.get("step", "step3_recon")
        record_key = request.form.get("record_key", "")
        if not file:
            return jsonify({"error": "没有收到图片"}), 400
        file_bytes = file.read()
        uploaded_hash = hashlib.sha256(file_bytes).hexdigest()
        record_dir = os.path.join(RESULTS_DIR, record_key)
        stored_file = os.path.join(record_dir, f"{step}.png")
        if not os.path.exists(stored_file):
            return jsonify({"error": f"找不到记录 {record_key}/{step}"}), 404
        with open(stored_file, "rb") as f:
            stored_hash = hashlib.sha256(f.read()).hexdigest()
        match = (uploaded_hash == stored_hash)
        return jsonify({"match": match, "step": step, "uploaded_hash": uploaded_hash, "stored_hash": stored_hash, "record_key": record_key})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download/<record_key>/<step>", methods=["GET"])
def download_image(record_key, step):
    valid_steps = ["original", "step1_low", "step1_high", "step2_low", "step2_high", "step3_recon"]
    if step not in valid_steps:
        return jsonify({"error": "无效步骤"}), 400
    file_path = os.path.join(RESULTS_DIR, record_key, f"{step}.png")
    if not os.path.exists(file_path):
        return jsonify({"error": "文件不存在"}), 404
    return send_file(file_path, as_attachment=True, download_name=f"{step}.png")

@app.route("/audit/<record_key>", methods=["GET"])
def get_audit(record_key):
    audit_file = os.path.join(RESULTS_DIR, record_key, "audit.json")
    if not os.path.exists(audit_file):
        return jsonify({"error": "找不到审计记录"}), 404
    with open(audit_file) as f:
        return jsonify(json.load(f))

if __name__ == "__main__":
    print("启动 SolMedRecon API...")
    app.run(host="0.0.0.0", port=5000, debug=False)
