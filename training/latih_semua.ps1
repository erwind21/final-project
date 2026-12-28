# Menjalankan semua training berurutan. Learning rate dipilih dari hasil validasi, bukan data uji.
param([string]$Python = "python")
$ErrorActionPreference = "Continue"
foreach ($m in "mobilenetv2", "resnet50") {
    foreach ($lr in "1e-4", "3e-4") { & $Python "$PSScriptRoot\2_latih.py" $m --lr $lr }
}
& $Python "$PSScriptRoot\2_latih.py" mobilenetv2 --lr 3e-4 --acak
& $Python "$PSScriptRoot\3_ekspor.py"
& $Python "$PSScriptRoot\4_evaluasi.py"
& $Python "$PSScriptRoot\5_data_web.py"
& $Python "$PSScriptRoot\6_analisis_kesalahan.py"
