# One-time Google Cloud setup for the app's Google voices.
#
# Makes a NEW project that holds only Text-to-Speech, so cutting its billing
# can break nothing else. Then: a key that can call Text-to-Speech only, a
# budget that posts to Pub/Sub, and the kill-switch function that removes
# billing at the first cent. Read docs/google-tts-setup.html first.
#
#   .\setup.ps1 -ProjectId tts-free-12345 -BillingAccount 0X0X0X-0X0X0X-0X0X0X -Currency EUR
#
# Needs the gcloud CLI, signed in (gcloud auth login) as the billing account owner.

param(
    [Parameter(Mandatory)] [string] $ProjectId,
    [string] $BillingAccount,
    [string] $Currency = "EUR",
    [string] $Region = "europe-west1",
    [switch] $DryRun,
    [switch] $Test,        # send a fake cost of 5 and show the log; refused once armed
    [switch] $Arm          # only redeploy the function with DRY_RUN=0, then stop
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# A window opened before the gcloud install does not have it on PATH yet.
if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    $bin = "$env:LOCALAPPDATA\Google\Cloud SDK\google-cloud-sdk\bin"
    if (Test-Path "$bin\gcloud.cmd") { $env:PATH = "$bin;$env:PATH" }
    else { throw "gcloud is not installed. See docs/google-tts-setup.html, step 1." }
}
function Run([string[]] $cmd) {
    Write-Host "> gcloud $($cmd -join ' ')" -ForegroundColor Cyan
    & gcloud @cmd
    if ($LASTEXITCODE -ne 0) { throw "gcloud failed: $($cmd -join ' ')" }
}

function Deploy([string] $dry) {
    Run @("functions", "deploy", "tts-killswitch", "--gen2", "--project=$ProjectId",
          "--region=$Region", "--runtime=python312", "--source=$here",
          "--entry-point=stop_billing", "--trigger-topic=billing-killswitch",
          "--set-env-vars=TARGET_PROJECT=$ProjectId,THRESHOLD=0.01,DRY_RUN=$dry")
}
if ($Arm) { Deploy "0"; Write-Host "Kill switch armed." -ForegroundColor Green; exit 0 }

if ($Test) {
    # An armed function would really remove billing, so test only in dry run.
    $dry = (& gcloud functions describe tts-killswitch --gen2 --region=$Region --project=$ProjectId `
            --format="value(serviceConfig.environmentVariables.DRY_RUN)")
    if ($dry -ne "1") { throw "The kill switch is armed (DRY_RUN=$dry). A test would remove billing. Not sent." }
    # The \" form survives both Windows PowerShell 5.1 and 7 on the way to gcloud.cmd.
    Run @("pubsub", "topics", "publish", "billing-killswitch", "--project=$ProjectId",
          '--message={\"costAmount\":5,\"budgetAmount\":1}')
    Write-Host "Waiting 40 seconds for the log..."
    Start-Sleep -Seconds 40
    & gcloud functions logs read tts-killswitch --gen2 --region=$Region --project=$ProjectId --limit=10
    Write-Host "Look for: DRY_RUN: would remove billing from $ProjectId" -ForegroundColor Green
    exit 0
}

if (-not $BillingAccount) { throw "-BillingAccount is needed for the first setup." }

# 1. A project of its own, linked to billing (Google requires billing for TTS).
$exists = (& gcloud projects list --filter="projectId=$ProjectId" --format="value(projectId)")
if (-not $exists) { Run @("projects", "create", $ProjectId) }
Run @("billing", "projects", "link", $ProjectId, "--billing-account=$BillingAccount")
Run @("services", "enable", "--project=$ProjectId",
      "texttospeech.googleapis.com", "apikeys.googleapis.com",
      "pubsub.googleapis.com", "cloudfunctions.googleapis.com",
      "run.googleapis.com", "cloudbuild.googleapis.com", "eventarc.googleapis.com",
      "artifactregistry.googleapis.com", "billingbudgets.googleapis.com",
      "cloudbilling.googleapis.com")

# 2. A key that can call Text-to-Speech and nothing else.
Run @("services", "api-keys", "create", "--project=$ProjectId",
      "--display-name=tts-app", "--api-target=service=texttospeech.googleapis.com")

# 3. The topic the budget posts to, and the budget. The amount only matters for
#    e-mails; the function reads the cost itself. Budget notices arrive
#    several times a day whatever the amount.
# A new project can refuse a topic with no region ("organization policy").
Run @("pubsub", "topics", "create", "billing-killswitch", "--project=$ProjectId",
      "--message-storage-policy-allowed-regions=$Region")
# --billing-project: the Budgets API needs a quota project, or it says "SERVICE_DISABLED".
Run @("billing", "budgets", "create", "--billing-project=$ProjectId", "--billing-account=$BillingAccount",
      "--display-name=tts-killswitch-$ProjectId", "--budget-amount=1.00$Currency",
      "--filter-projects=projects/$ProjectId",
      "--notifications-rule-pubsub-topic=projects/$ProjectId/topics/billing-killswitch",
      "--threshold-rule=percent=0.01")

# 4. The function. DRY_RUN=1 on the first deploy, so the test in the guide
#    cannot cut anything;
#    deploy again with -Arm to arm it.
Deploy $(if ($DryRun) { "1" } else { "0" })

# 5. Let the function's identity remove billing from THIS project only.
#    Project Billing Manager can unlink, not link, and not touch the account.
$number = (& gcloud projects describe $ProjectId --format="value(projectNumber)")
$sa = "$number-compute@developer.gserviceaccount.com"
Run @("projects", "add-iam-policy-binding", $ProjectId,
      "--member=serviceAccount:$sa", "--role=roles/billing.projectManager")

Write-Host ""
Write-Host "Done. Your key:" -ForegroundColor Green
& gcloud services api-keys list --project=$ProjectId --format="value(name)" |
    ForEach-Object { & gcloud services api-keys get-key-string $_ --format="value(keyString)" }
Write-Host "Paste it into the app: Settings > Google Cloud voices > Google Cloud TTS key."
