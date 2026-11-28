Param(
	[Parameter(ValueFromRemainingArguments=$true)]
	[String[]]$args
)

# Launch Tree Studio using the existing .venv without rebuilding.
# Extra arguments are passed through, e.g. --db PATH.
& "$PSScriptRoot\run.ps1" --tree-studio @args
exit $LASTEXITCODE
