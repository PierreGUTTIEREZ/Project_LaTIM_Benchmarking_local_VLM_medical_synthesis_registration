# Depuis le PC, juste avant le lancement. Aucun calcul GPU ; -Apercu n'écrit rien.
param(
    [Parameter(Mandatory)] [DateTimeOffset] $Debut,
    [Parameter(Mandatory)] [DateTimeOffset] $Fin,
    [Parameter(Mandatory)] [string] $Accord,
    [switch] $VerrouAdopte,
    [switch] $Apercu,
    [Parameter(Mandatory)] [string] $Responsable,
    [Parameter(Mandatory)] [string] $Station,
    [string] $Cle
)
$ErrorActionPreference = 'Stop'
if ($Fin -le $Debut -or -not $Accord.Trim() -or -not $VerrouAdopte) {
    throw 'Renseigner un créneau convenu et passer -VerrouAdopte seulement après adoption réelle.'
}
$optionsSsh = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes')
if ($Cle) { $optionsSsh += @('-i', $Cle, '-o', 'IdentitiesOnly=yes') }
$pcAvant = [DateTimeOffset]::UtcNow
$heureServeur = & ssh @optionsSsh -- $Station 'date -u +%Y-%m-%dT%H:%M:%SZ'
if ($LASTEXITCODE -ne 0) { throw 'Lecture horloge serveur impossible.' }
$pcApres = [DateTimeOffset]::UtcNow
$milieu = $pcAvant.AddTicks([long](($pcApres.Ticks - $pcAvant.Ticks) / 2))
$decalage = [DateTimeOffset]::Parse($heureServeur.Trim()) - $milieu
$incertitude = [TimeSpan]::FromSeconds(($pcApres - $pcAvant).TotalSeconds / 2 + 1)
$reservation = @{
    enabled = -not $Apercu
    group = 'groupe32'
    responsible = $Responsable
    agreement = $Accord
    start = $Debut.Add($decalage).Add($incertitude).ToString('o')
    end = $Fin.Add($decalage).Subtract($incertitude).ToString('o')
    agreed_start_pc = $Debut.ToString('o')
    agreed_end_pc = $Fin.ToString('o')
    server_minus_pc_seconds = $decalage.TotalSeconds
    clock_uncertainty_seconds = $incertitude.TotalSeconds
    clock_checked_server_at = $heureServeur.Trim()
    shared_lock_adopted = $true
    lock = '/home/student/coordination/gpu0.lock'
} | ConvertTo-Json
if ($Apercu) { $reservation; exit 0 }
$reservation | & ssh @optionsSsh -- $Station 'umask 077; r="$HOME/projets/groupe32/runs"; t=$(mktemp "$r/.reservation.XXXXXX") && { if cat > "$t" && mv "$t" "$r/reservation.json"; then exit 0; fi; rm -f "$t"; exit 1; }'
if ($LASTEXITCODE -ne 0) { throw 'Écriture de la réservation impossible.' }
Write-Output 'Créneau écrit en heure serveur, accord humain conservé en heure PC. Aucun job lancé.'
