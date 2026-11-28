Param(
	[Parameter(ValueFromRemainingArguments=$true)]
	[String[]]$args
)

# Build (venv + deps + models) and launch Tree Studio instead of Face-Local.
# Extra arguments are passed through, e.g. --db PATH.
& "$PSScriptRoot\build_and_run.ps1" --tree-studio @args
exit $LASTEXITCODE
