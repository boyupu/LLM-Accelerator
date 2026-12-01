# QKV 多核執行

完整操作方式、direct／legacy 搬移、容量限制和比較結果請見 [QKV 主指南](../../../QKV_GUIDE.md)。

從專案根目錄執行：

```powershell
.\run.ps1 --model transformer_prefill_4l_4h --backend accelerator --cores 2 --mode qkv --qkv-block 3
```

單元測試使用 `python3 new_code/examples/transformer/test_qkv.py`。
