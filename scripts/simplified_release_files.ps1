# File-level switch for prepared, verified release entry files.

function Get-SimplifiedEntryPath([string]$Path) {
    $sessionPath = $ExecutionContext.SessionState.Path
    $provider = $null
    $drive = $null
    $native = $sessionPath.GetUnresolvedProviderPathFromPSPath($Path, [ref]$provider, [ref]$drive)
    if ($provider.Name -ne 'FileSystem') {
        throw "Release entry path must use the FileSystem provider: $Path"
    }
    # Provider-qualified relative paths can remain relative after translation.
    return [IO.Path]::GetFullPath($native, $sessionPath.CurrentFileSystemLocation.ProviderPath)
}

function Get-SimplifiedEntrySha256([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    try {
        return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream))
    } finally {
        $stream.Dispose()
    }
}

function Invoke-SimplifiedEntryLock([scriptblock]$Action) {
    # The release writer owns one pair at a time. A path-derived name lets
    # different spellings of the same Windows entries bypass the lock.
    $mutex = [Threading.Mutex]::new($false, 'Global\ITA-Simplified-Release-Entries')
    $held = $false
    try {
        try {
            $held = $mutex.WaitOne(3000)
        } catch [Threading.AbandonedMutexException] {
            $held = $true
        }
        if (-not $held) { throw 'Another release switch is in progress.' }
        & $Action
    } finally {
        if ($held) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
}

function Copy-SimplifiedEntryAtomically(
    [string]$Source, [string]$Destination, [string]$SourceSha256, [string]$CurrentSha256,
    [hashtable]$SwitchExpected = $null
) {
    $next = "$Destination.ita-next-$([guid]::NewGuid().ToString('N'))"
    $copyFailure = $null
    $moved = $false
    try {
        [IO.File]::Copy($Source, $next, $false)
        # Bind the bytes being installed to the prepared entry or backup receipt.
        if ((Get-SimplifiedEntrySha256 $next) -ne $SourceSha256) {
            throw "Staged release entry differs from checked source: $Source"
        }
        if ((Get-SimplifiedEntrySha256 $Destination) -ne $CurrentSha256) {
            throw "Release entry changed before replacement: $Destination"
        }
        # The move may install these checked bytes before its caller sees a
        # result. The original lock still owns compensation for this member.
        if ($null -ne $SwitchExpected) { $SwitchExpected[$Destination] = $SourceSha256 }
        [IO.File]::Move($next, $Destination, $true)
        $moved = $true
    } catch {
        $copyFailure = $_
        throw
    } finally {
        if (-not $moved) {
            try {
                [IO.File]::Delete($next)
            } catch {
                # A sharing violation during cleanup cannot replace the original failure.
                if ($null -eq $copyFailure) { throw }
                throw [AggregateException]::new('Release entry replacement and temporary file cleanup both failed.',
                    [Exception[]]@($copyFailure.Exception, $_.Exception))
            }
        }
    }
}

function Publish-SimplifiedEntryReceipt([string]$Path, [hashtable]$Receipt) {
    $next = "$Path.ita-next-$([guid]::NewGuid().ToString('N'))"
    $failure = $null
    $published = $false
    try {
        [IO.File]::WriteAllText($next, ($Receipt | ConvertTo-Json -Compress))
        # Publish only a complete receipt and refuse a concurrent creation.
        [IO.File]::Move($next, $Path, $false)
        $published = $true
    } catch {
        $failure = $_
        throw
    } finally {
        if (-not $published) {
            try {
                [IO.File]::Delete($next)
            } catch {
                if ($null -eq $failure) { throw }
                throw [AggregateException]::new('Release entry receipt publication and temporary file cleanup both failed.',
                    [Exception[]]@($failure.Exception, $_.Exception))
            }
        }
    }
}

function Restore-SimplifiedReleaseEntriesFromBackup {
    param(
        [Parameter(Mandatory)][string]$PointerPath,
        [Parameter(Mandatory)][string]$ShortcutPath,
        [Parameter(Mandatory)][string]$BackupDirectory,
        [hashtable]$ExpectedCurrent = @{},
        [switch]$CompensateSwitch
    )

    Invoke-SimplifiedEntryLock {
        $entries = @(
            @{ backup = 'current.json'; destination = $PointerPath },
            @{ backup = 'stable.lnk'; destination = $ShortcutPath }
        )
        $receiptPath = [IO.Path]::Combine($BackupDirectory, 'installed-entries.json')
        $receipt = ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($receiptPath)) -AsHashtable -ErrorAction Stop
        $restore = @()
        foreach ($entry in $entries) {
            $saved = $receipt[$entry.backup]
            if ($saved.destination -ne $entry.destination -or
                $saved.sha256 -notmatch '^[0-9a-fA-F]{64}$' -or
                $saved.backup_sha256 -notmatch '^[0-9a-fA-F]{64}$') {
                throw 'Rollback receipt does not match the selected release entries.'
            }
            $original = [IO.Path]::Combine($BackupDirectory, $entry.backup)
            $expected = $saved.backup_sha256
            if ((Get-SimplifiedEntrySha256 $original) -ne $expected) {
                throw "Rollback backup differs from receipt: $original"
            }
            $successor = $saved.sha256
            $guard = $null
            if ($ExpectedCurrent.Count) {
                $guard = $ExpectedCurrent[$entry.destination]
                if ($guard -notmatch '^[0-9a-fA-F]{64}$' -or $guard -notin @($successor, $expected)) {
                    throw "Release entry changed after this switch: $($entry.destination)"
                }
                if ($CompensateSwitch) {
                    # The in-flight switch recorded which members it could
                    # have moved. Even that record cannot expand the receipt.
                    $successor = $guard
                }
            }
            $restore += @{ source = $original; destination = $entry.destination; sha256 = $expected;
                current_sha256 = $successor; guard_sha256 = $guard }
        }
        # A manual rollback owns the entry pair. Each member may already be
        # restored after an interruption, but a newer pair must stay intact.
        if (-not $CompensateSwitch) {
            foreach ($entry in $restore) {
                $actual = Get-SimplifiedEntrySha256 $entry.destination
                if ($actual -ne $entry.sha256 -and ($actual -ne $entry.current_sha256 -or
                    ($null -ne $entry.guard_sha256 -and $actual -ne $entry.guard_sha256))) {
                    throw "Release entry changed after this switch: $($entry.destination)"
                }
            }
        }
        $failures = @()
        # Recheck each target before writing. An in-flight switch can compensate
        # its unchanged member even if an external writer changed its peer.
        foreach ($entry in $restore) {
            try {
                $actual = if ([IO.File]::Exists($entry.destination)) {
                    Get-SimplifiedEntrySha256 $entry.destination
                }
                if ($actual -eq $entry.sha256) { continue }
                if ($actual -ne $entry.current_sha256) {
                    throw "Release entry changed after this switch: $($entry.destination)"
                }
                Copy-SimplifiedEntryAtomically $entry.source $entry.destination $entry.sha256 $entry.current_sha256
                if ((Get-SimplifiedEntrySha256 $entry.destination) -ne $entry.sha256) {
                    throw "Rollback readback differs from backup: $($entry.destination)"
                }
            } catch {
                $failures += $_.Exception
            }
        }
        if ($failures.Count) {
            throw [AggregateException]::new('Release entry rollback failed.', [Exception[]]$failures)
        }
    }
}

function Restore-SimplifiedReleaseEntries {
    param(
        [Parameter(Mandatory)][string]$PointerPath,
        [Parameter(Mandatory)][string]$ShortcutPath,
        [Parameter(Mandatory)][string]$BackupDirectory,
        [hashtable]$ExpectedCurrent = @{}
    )

    $PointerPath = Get-SimplifiedEntryPath $PointerPath
    $ShortcutPath = Get-SimplifiedEntryPath $ShortcutPath
    $BackupDirectory = Get-SimplifiedEntryPath $BackupDirectory
    $canonicalExpected = @{}
    foreach ($path in $ExpectedCurrent.Keys) {
        $canonicalExpected[(Get-SimplifiedEntryPath $path)] = $ExpectedCurrent[$path]
    }
    Restore-SimplifiedReleaseEntriesFromBackup -PointerPath $PointerPath -ShortcutPath $ShortcutPath `
        -BackupDirectory $BackupDirectory -ExpectedCurrent $canonicalExpected
}

function Set-SimplifiedReleaseEntries {
    param(
        [Parameter(Mandatory)][string]$PointerPath,
        [Parameter(Mandatory)][string]$ShortcutPath,
        [Parameter(Mandatory)][string]$NextPointer,
        [Parameter(Mandatory)][string]$NextShortcut,
        [Parameter(Mandatory)][string]$BackupDirectory,
        [Parameter(Mandatory)][scriptblock]$Verify,
        [ValidatePattern('\A[0-9a-fA-F]{64}\z')][string]$ExpectedCurrentPointerSha256,
        [ValidatePattern('\A[0-9a-fA-F]{64}\z')][string]$ExpectedCurrentShortcutSha256
    )

    if (-not $PSBoundParameters.ContainsKey('ExpectedCurrentPointerSha256') -or
        -not $PSBoundParameters.ContainsKey('ExpectedCurrentShortcutSha256')) {
        throw 'Both expected current release entry hashes must be supplied together.'
    }
    $PointerPath = Get-SimplifiedEntryPath $PointerPath
    $ShortcutPath = Get-SimplifiedEntryPath $ShortcutPath
    $NextPointer = Get-SimplifiedEntryPath $NextPointer
    $NextShortcut = Get-SimplifiedEntryPath $NextShortcut
    $BackupDirectory = Get-SimplifiedEntryPath $BackupDirectory
    Invoke-SimplifiedEntryLock {
        $entries = @(
            @{ backup = 'current.json'; destination = $PointerPath; source = $NextPointer;
                predecessor_sha256 = $ExpectedCurrentPointerSha256 },
            @{ backup = 'stable.lnk'; destination = $ShortcutPath; source = $NextShortcut;
                predecessor_sha256 = $ExpectedCurrentShortcutSha256 }
        )
        # A different switch may have finished after the caller prepared its candidate.
        foreach ($entry in $entries) {
            if ((Get-SimplifiedEntrySha256 $entry.destination) -ne $entry.predecessor_sha256) {
                throw "Current release entry differs from the expected predecessor: $($entry.destination)"
            }
        }
        $receiptPath = [IO.Path]::Combine($BackupDirectory, 'installed-entries.json')
        if ([IO.File]::Exists($receiptPath) -or [IO.Directory]::Exists($receiptPath)) {
            throw "Release entry receipt already exists: $receiptPath"
        }
        $expected = @{}
        $installed = @{}
        foreach ($entry in $entries) {
            $backup = [IO.Path]::Combine($BackupDirectory, $entry.backup)
            [IO.File]::Copy($entry.destination, $backup, $false)
            $expected[$entry.destination] = Get-SimplifiedEntrySha256 $backup
            if ($expected[$entry.destination] -ne $entry.predecessor_sha256) {
                throw "Release entry backup differs from the expected predecessor: $($entry.destination)"
            }
            $installed[$entry.backup] = @{
                destination = $entry.destination
                sha256 = Get-SimplifiedEntrySha256 $entry.source
                backup_sha256 = $expected[$entry.destination]
            }
        }
        Publish-SimplifiedEntryReceipt $receiptPath $installed
        try {
            foreach ($entry in $entries) {
                $successor = $installed[$entry.backup].sha256
                Copy-SimplifiedEntryAtomically $entry.source $entry.destination $successor `
                    $expected[$entry.destination] $expected
            }
            $verificationOutput = & {
                # PowerShell records native exits in global scope, including
                # calls from module-bound callbacks. Isolate the prior value
                # so a PowerShell-only readback cannot inherit an old failure.
                $previousExit = Get-Variable -Name LASTEXITCODE -Scope Global -ErrorAction Ignore
                $previousExitCode = if ($previousExit) { $previousExit.Value }
                $global:LASTEXITCODE = $null
                $runReadback = {
                    param([scriptblock]$Readback)
                    $ErrorActionPreference = 'Stop'
                    $PSNativeCommandUseErrorActionPreference = $true
                    & $Readback 2>&1 | ForEach-Object {
                        if ($_ -is [System.Management.Automation.ErrorRecord]) { throw $_ }
                        $_
                    }
                }
                try {
                    try {
                        # Closures use their module's preferences. Set the
                        # temporary error mode inside that scope as well.
                        if ($null -ne $Verify.Module) { & $Verify.Module $runReadback $Verify }
                        else { & $runReadback $Verify }
                        $nativeExitCode = $global:LASTEXITCODE
                    } catch [System.Management.Automation.NativeCommandExitException] {
                        $nativeExitCode = $_.Exception.ExitCode
                    }
                    if ($null -ne $nativeExitCode -and $nativeExitCode -ne 0) {
                        $failure = [InvalidOperationException]::new("Native release verification exited with code $nativeExitCode.")
                        $failure.Data['ExitCode'] = $nativeExitCode
                        throw $failure
                    }
                } finally {
                    if ($null -eq $global:LASTEXITCODE) {
                        if ($previousExit) { $global:LASTEXITCODE = $previousExitCode }
                        else { Remove-Variable -Name LASTEXITCODE -Scope Global -ErrorAction Ignore }
                    }
                }
            }
            foreach ($entry in $entries) {
                if ((Get-SimplifiedEntrySha256 $entry.destination) -ne $installed[$entry.backup].sha256) {
                    throw "Release entry changed during verification: $($entry.destination)"
                }
            }
            $verificationOutput
        } catch {
            $switchFailure = $_
            try {
                Restore-SimplifiedReleaseEntriesFromBackup -PointerPath $PointerPath -ShortcutPath $ShortcutPath `
                    -BackupDirectory $BackupDirectory -ExpectedCurrent $expected -CompensateSwitch
            } catch {
                throw [AggregateException]::new('Release entry switch and rollback both failed.',
                    [Exception[]]@($switchFailure.Exception, $_.Exception))
            }
            throw $switchFailure
        }
    }
}
