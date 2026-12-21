# Deploy to Azure Container Apps: every command explained

**Target:** the UI is public (external ingress) and the API is private (internal ingress, reachable only by the UI).
**Budget:** under ₹1,000/month. ACR Basic costs about ₹420/month; Container Apps stays inside the free monthly grant if it scales to zero.

```
Browser ──HTTPS──> portfolio-ui (Container App, external)
                        │ BACKEND_URL (internal HTTPS)
                        ▼
                   portfolio-api (Container App, internal) ──> Groq / OpenAI / Azure OpenAI
Images pulled from Azure Container Registry (ACR) with a managed identity (no passwords).
```

All commands are for **PowerShell** in VS Code, run from the project root folder.

---

## 0. One-time setup

```powershell
winget install -e --id Microsoft.AzureCLI
```
Installs the Azure CLI (`az`). **Close and reopen the terminal** afterwards so `az` is on the PATH.

```powershell
az version
```
Confirms the CLI is installed.

```powershell
az login
```
Opens the browser to sign in. The CLI then acts on your Azure account.

```powershell
az account show --output table
```
Shows which subscription you're using (your free trial).

```powershell
az extension add --name containerapp --upgrade
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
```
Adds the Container Apps commands and enables the Container Apps and logging services on your subscription (needed once per subscription).

**Set a budget first:** Azure portal → *Cost Management* → *Budgets* → *Add*: ₹1,000/month, with alerts at 50%, 80% and 100%.

---

## 1. Variables (reused by every command below)

```powershell
$RG  = "rg-agentic-portfolio"
$LOC = "centralindia"
$ACR = "acrportfolio$(Get-Random -Maximum 99999)"   # must be globally unique, lowercase letters/numbers only
$ENV = "env-agentic-portfolio"
$ACR
```
`$ACR` prints the generated registry name. **Write it down**, because new terminals lose these variables.

---

## 2. Resource group

```powershell
az group create --name $RG --location $LOC
```
A resource group is a folder for every resource in this project. Deleting it removes everything at once (step 9).

---

## 3. Container registry (stores your Docker images)

```powershell
az acr create --resource-group $RG --name $ACR --sku Basic
```
Creates a private Docker registry. Basic is the cheapest tier.

```powershell
az acr login --name $ACR
```
Logs your local Docker into the registry so `docker push` is allowed.

---

## 4. Build and push the images

```powershell
docker build -t "$ACR.azurecr.io/portfolio-api:v1" ./backend
docker build -t "$ACR.azurecr.io/portfolio-ui:v1" ./frontend
```
Builds each image with a tag of the form `registry/name:version`. The tag says where the image will be pushed.

```powershell
docker push "$ACR.azurecr.io/portfolio-api:v1"
docker push "$ACR.azurecr.io/portfolio-ui:v1"
```
Uploads the images to Azure. Only changed layers are uploaded, which is why the Dockerfiles copy `requirements.txt` before the code.

> **Alternative:** `az acr build --registry $ACR --image portfolio-api:v1 ./backend` builds in Azure instead of on your laptop. ACR Tasks can be blocked on free-credit subscriptions; if it fails, use the docker commands above.

```powershell
az acr repository list --name $ACR --output table
```
Confirms both images are in the registry.

---

## 5. Container Apps environment

```powershell
az containerapp env create --name $ENV --resource-group $RG --location $LOC
```
An environment is a shared, private network plus logging (Log Analytics) for your container apps. Apps in the same environment can talk to each other internally. This takes 2–3 minutes.

---

## 6. Deploy the API (private)

```powershell
az containerapp create `
  --name portfolio-api --resource-group $RG --environment $ENV `
  --image "$ACR.azurecr.io/portfolio-api:v1" `
  --registry-server "$ACR.azurecr.io" --registry-identity system `
  --ingress internal --target-port 8000 `
  --cpu 1.0 --memory 2.0Gi `
  --min-replicas 0 --max-replicas 1 `
  --secrets "groq-key=PASTE_YOUR_GROQ_KEY" `
  --env-vars "GROQ_API_KEY=secretref:groq-key" "LLM_PROVIDER=groq"
```
| Flag | Meaning |
|---|---|
| `--registry-identity system` | The app pulls images with a **managed identity**: no registry password stored anywhere |
| `--ingress internal` | Only reachable from inside the environment, not from the internet |
| `--target-port 8000` | The port uvicorn listens on in the container |
| `--cpu 1.0 --memory 2.0Gi` | Enough for the embedding and reranker models |
| `--min-replicas 0` | **Scales to zero** when idle, so you pay nothing while nobody uses it |
| `--secrets` + `secretref:` | The key is stored as an encrypted secret and injected as an environment variable, never in the image or in Git |

```powershell
$API_FQDN = az containerapp show --name portfolio-api --resource-group $RG --query properties.configuration.ingress.fqdn --output tsv
$API_FQDN
```
Reads the API's **internal** address (`portfolio-api.internal.<env>.azurecontainerapps.io`).

---

## 7. Deploy the UI (public)

```powershell
az containerapp create `
  --name portfolio-ui --resource-group $RG --environment $ENV `
  --image "$ACR.azurecr.io/portfolio-ui:v1" `
  --registry-server "$ACR.azurecr.io" --registry-identity system `
  --ingress external --target-port 3000 `
  --cpu 0.5 --memory 1.0Gi `
  --min-replicas 0 --max-replicas 1 `
  --env-vars "BACKEND_URL=https://$API_FQDN" "GITHUB_USER=your-github-username" "GITHUB_REPO=agentic-ai-portfolio"
```
`--ingress external` gives a public HTTPS URL with a free certificate. `BACKEND_URL` is read **at runtime** by the Next.js proxy, so the same image works locally and on Azure.

```powershell
az containerapp show --name portfolio-ui --resource-group $RG --query properties.configuration.ingress.fqdn --output tsv
```
Prints your public URL. Open it with `https://` in front. The first request after idle takes about 30–60 seconds (cold start).

---

## 8. Day-to-day operations

```powershell
az containerapp logs show --name portfolio-api --resource-group $RG --follow
```
Streams live logs from the container (Ctrl+C to stop).

```powershell
docker build -t "$ACR.azurecr.io/portfolio-api:v2" ./backend
docker push "$ACR.azurecr.io/portfolio-api:v2"
az containerapp update --name portfolio-api --resource-group $RG --image "$ACR.azurecr.io/portfolio-api:v2"
```
Releases a new version. Container Apps creates a new **revision** and moves traffic to it once it's healthy.

```powershell
az containerapp revision list --name portfolio-api --resource-group $RG --output table
```
Lists the revisions (versions) you can roll back to.

```powershell
az containerapp update --name portfolio-api --resource-group $RG --min-replicas 1
az containerapp update --name portfolio-ui  --resource-group $RG --min-replicas 1
```
**Interview day:** keeps one replica warm so there's no cold start. **Set it back to 0 afterwards** to stop paying.

```powershell
az containerapp secret set --name portfolio-api --resource-group $RG --secrets "groq-key=NEW_KEY"
$REV = az containerapp show --name portfolio-api --resource-group $RG --query properties.latestRevisionName --output tsv
az containerapp revision restart --name portfolio-api --resource-group $RG --revision $REV
```
Rotates the API key without rebuilding the image. Secrets are read at start-up, so the restart applies the new value.

---

## 9. Clean up (stop all costs)

```powershell
az group delete --name $RG --yes --no-wait
```
Deletes the resource group and everything inside it: registry, apps, environment and logs.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `az` not recognised | Reopen the terminal after installing |
| Image pull fails with an authorization error | Wait 1–2 minutes for the role assignment, or run `az acr update -n $ACR --admin-enabled true` and pass `--registry-username`/`--registry-password` from `az acr credential show -n $ACR` |
| UI shows "API offline" | Check `BACKEND_URL` uses `https://` + the internal FQDN; check the API logs |
| Slow first request | That's the cold start from scale-to-zero; set `--min-replicas 1` during demos |
