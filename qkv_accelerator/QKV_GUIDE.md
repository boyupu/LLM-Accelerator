# QKV 實驗入口已整合

請閱讀 [主專案 QKV 指南](../new_code/examples/transformer/QKV_GUIDE.md)。

在專案根目錄執行 `./run_qkv.ps1`，或透過 `./run.ps1 --model transformer_prefill_4l_4h --backend accelerator --cores 2 --alpa off --mode baseline --qkv-block 3` 指定模型與切分。

本目錄的 `run_qkv.ps1` 保留為相容入口，會呼叫根目錄腳本。
