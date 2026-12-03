# Run the WP0.2 preprocessing for the given datasets in sequence, then the quality selection.
# Usage: .\RealEEG\run_all.ps1 gigadb eegmmidb ssvep   (from the G1_G4_clean folder)
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Datasets)
$py = "C:/Users/CLIC/Desktop/ProjectByZhao/ESI/.venv/Scripts/python.exe"
foreach ($d in $Datasets) {
    & $py -u -m RealEEG.pipeline --dataset $d --jobs 10 --overwrite
    & $py -u -m RealEEG.select_subjects --datasets $d
}
