$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
& 'D:\Anaconda3\envs\pytorch\python.exe' @args
exit $LASTEXITCODE
