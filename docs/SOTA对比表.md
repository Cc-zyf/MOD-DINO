# SOTA comparison (5-fold, Dice mean ± std)

Reproduced from the experimental record (Table 1 of the manuscript draft).
Column order follows the original table: **BUSI / DDTI / TN3K / UDIAT**.

| Method | BUSI | DDTI | TN3K | UDIAT | Overall |
|---|---|---|---|---|---|
| Swin-Unet | 0.7038±0.0330 | 0.6550±0.0409 | 0.7779±0.0041 | 0.6289±0.0397 | 0.6914±0.0656 |
| U-Net (R34) | 0.7345±0.0179 | 0.6616±0.0284 | 0.7349±0.0582 | 0.6956±0.0314 | 0.7066±0.0463 |
| U-Net++ (R34) | 0.7368±0.0167 | 0.6752±0.0325 | 0.7632±0.0123 | 0.7132±0.0609 | 0.7221±0.0469 |
| DeepLabV3+ (R34) | 0.7431±0.0180 | 0.6837±0.0185 | 0.7437±0.0255 | 0.7315±0.0517 | 0.7255±0.0384 |
| GDSSA-Net | 0.7408±0.0212 | 0.7605±0.0188 | 0.7380±0.0065 | 0.6726±0.0503 | 0.7280±0.0432 |
| FreqConvMamba | 0.7460±0.0184 | 0.6979±0.0223 | 0.7990±0.0049 | 0.6868±0.0468 | 0.7324±0.0521 |
| TransUNet | 0.7425±0.0246 | 0.7156±0.0280 | 0.8156±0.0046 | 0.7062±0.0176 | 0.7450±0.0479 |
| GroupD-MixNet | 0.7715±0.0164 | 0.7149±0.0154 | 0.8127±0.0032 | 0.7642±0.0405 | 0.7659±0.0415 |
| Attention U-Net | 0.7352±0.0243 | 0.7619±0.0072 | 0.8161±0.0033 | 0.7533±0.0395 | 0.7666±0.0377 |
| HFA-UNet | 0.7580±0.0088 | 0.8103±0.0180 | 0.8020±0.0259 | 0.7767±0.0212 | 0.7867±0.0278 |
| nnU-Net v2 | 0.7961±0.0186 | 0.8286±0.0137 | 0.8231±0.0025 | 0.8304±0.0273 | 0.8195±0.0217 |
| FINet | 0.8101±0.0209 | 0.8274±0.0233 | 0.8333±0.0058 | 0.8418±0.0227 | 0.8281±0.0216 |
| SegDINO (baseline) | 0.7975±0.0139 | 0.7875±0.0279 | 0.8242±0.0043 | 0.7948±0.0307 | 0.8010 |
| **MOD-DINO (ours)** | **0.8208±0.0144** | **0.8300±0.0167** | **0.8476±0.0035** | **0.8608±0.0140** | **0.8398** |

Overall = arithmetic mean over the four datasets; the overall standard deviation is not reported
for SegDINO / MOD-DINO because the four datasets are not samples of one distribution.

---

## Version note (important when assembling the manuscript)

The PDF export of this table (`最终对比.pdf`, generated on the other server) contains an **older
"Ours" row**:

| | BUSI | DDTI | TN3K | UDIAT | Overall |
|---|---|---|---|---|---|
| Ours (historical, pure dense-token version) | 0.8211±0.0155 | 0.8303±0.0208 | 0.8465±0.0033 | 0.8640±0.0151 | 0.8405 |

That row belongs to the pre-conditioner version of ②. The **current final model** (with ODTS
sub-patch reweighting, i.e. sandbox `v1v2v3` / MOD-DINO) is the one tabulated above:

| | BUSI | DDTI | TN3K | UDIAT | Overall |
|---|---|---|---|---|---|
| MOD-DINO (final) | 0.8208 | 0.8300 | 0.8476 | 0.8608 | 0.8398 |
| Difference vs historical | −0.03 pp | −0.03 pp | +0.11 pp | −0.32 pp | −0.07 pp |

Both versions beat every competing method on the overall mean; the final version is also better on TN3K.
**When submitting, use the final row and regenerate the figure/table from it** — do not mix the two.

Source of the baseline and ours rows: `results/component/component_summary.csv`
(SegDINO baseline = sandbox `A`, MOD-DINO = sandbox `v1v2v3`).
Source of the competing methods: the table in `最终对比.pdf` (experiments run on a separate server);
their per-fold summaries are not part of this repository.
