# PANNs Fold 1 ONNX and Cloudflare Browser Demo

## Export result

- Source checkpoint: `outputs/panns_aug_white_snr10_fold_1.pt`
- ONNX file: `web/models/panns-fold1.onnx`
- ONNX size: 308.44 MiB
- ONNX opset: 17
- Input: `waveform`, shape `[batch, 160000]`, float32
- Output: `logits`, shape `[batch, 50]`
- Spectrogram frontend: included

The ONNX file is 308.44 MiB. It is not suitable for the GitHub repository or
Pages file deployment and should be stored in R2.

## PyTorch versus ONNX verification

All 400 official ESC-50 fold 1 test clips were checked.

| Metric | Result |
|---|---:|
| PyTorch accuracy | 86.25% |
| ONNX accuracy | 86.25% |
| Prediction agreement | 100.00% |
| Maximum absolute logit difference | 0.000052 |
| Clips both matched the target | 345/400 |

This verifies parity on fold 1 test clips. It does not claim browser GPU
parity, upload-resampling parity, or new-device/browser accuracy until those
browser tests are run.

## Static page

`web/index.html` provides a 32 kHz audio upload and top-3 result display.
`web/app.js`:

1. Resamples uploaded audio with the Web Audio API.
2. Pads/trims it to 160,000 samples, equal to five seconds at 32 kHz.
3. Loads ONNX Runtime Web.
4. Prefers WebGPU and falls back to WASM.
5. Runs one batch.
6. Applies softmax.
7. Shows the top three class names and probabilities.

The model URL is intentionally a placeholder until an R2 public URL exists.

## R2 setup

1. Create an R2 bucket.
2. Upload `web/models/panns-fold1.onnx`.
3. Enable public access or connect a custom domain.
4. Set `MODEL_URL` in `web/app.js` to the exact HTTPS object URL.
5. Configure CORS to allow the Cloudflare Pages origin:

```json
[
  {
    "AllowedOrigins": ["https://YOUR-PAGES-PROJECT.pages.dev"],
    "AllowedMethods": ["GET", "HEAD"],
    "AllowedHeaders": ["Range", "Content-Type"],
    "ExposeHeaders": ["Accept-Ranges", "Content-Length", "Content-Range"]
  }
]
```

Do not expose write credentials in `app.js`, Git, or browser environment
variables.

## Cloudflare Pages setup

The static site can be deployed from `web/`:

```powershell
npx.cmd wrangler@latest pages deploy web --project-name esc50-panns-demo
```

This command requires authenticated Wrangler credentials. No R2 or Cloudflare
credentials were found in this environment during setup. The R2 upload and
Pages deployment are therefore not claimed as completed.

## How to recreate

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe export_panns_onnx.py
.\.venv\Scripts\python.exe verify_panns_onnx.py --limit 400
```
