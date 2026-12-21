/** The live-demo runbook shown on the DevOps page. Every command has a plain-English explanation. */
export type Command = { cmd: string; what: string };
export type CommandGroup = { title: string; intro: string; commands: Command[] };

export const RUNBOOK: CommandGroup[] = [
  {
    title: "1 · Git workflow",
    intro: "Make a small change (e.g. edit profile.ts), then push it and watch CI start on the right.",
    commands: [
      { cmd: "git status", what: "Shows which files changed and which are staged for the next commit." },
      { cmd: "git pull origin main", what: "Downloads the latest commits from GitHub and merges them, so you push on top of the newest code." },
      { cmd: "git checkout -b feature/demo-change", what: "Creates a new branch and switches to it. Work happens on branches, not directly on main." },
      { cmd: "git add .", what: "Stages all changed files in this folder: 'include these in the next commit'." },
      { cmd: 'git commit -m "feat: update portfolio profile"', what: "Saves a snapshot of the staged changes locally with a message (conventional commit style)." },
      { cmd: "git push -u origin feature/demo-change", what: "Uploads the branch to GitHub. -u links it so later you can just type git push." },
      { cmd: "git log --oneline -5", what: "Shows the last 5 commits in one line each: the history you just created." },
    ],
  },
  {
    title: "2 · Docker (local)",
    intro: "Build the two images and run the whole system the same way it runs in the cloud.",
    commands: [
      { cmd: "docker build -t portfolio-api ./backend", what: "Builds the backend image from backend/Dockerfile and names (tags) it portfolio-api." },
      { cmd: "docker build -t portfolio-ui ./frontend", what: "Builds the frontend image (multi-stage: install → build → small runtime image)." },
      { cmd: "docker images", what: "Lists local images and their sizes." },
      { cmd: "docker compose up --build -d", what: "Builds and starts both containers in the background using docker-compose.yml." },
      { cmd: "docker compose ps", what: "Shows running containers, their ports and health status." },
      { cmd: "docker compose logs -f api", what: "Streams the backend logs live (Ctrl+C to stop watching)." },
      { cmd: "docker compose down", what: "Stops and removes the containers (images stay)." },
    ],
  },
  {
    title: "3 · Azure deploy",
    intro: "Push the images to Azure Container Registry and run them on Azure Container Apps. Full guide: docs/DEPLOY_AZURE.md.",
    commands: [
      { cmd: "az login", what: "Signs the Azure CLI in to your Azure account (opens the browser)." },
      { cmd: "az group create -n rg-agentic-portfolio -l centralindia", what: "Creates a resource group: a folder that holds every resource of this project, so it can be deleted in one go." },
      { cmd: "az acr login --name $ACR", what: "Logs local Docker into your private Azure Container Registry." },
      { cmd: 'docker build -t "$ACR.azurecr.io/portfolio-api:v2" ./backend', what: "Builds the image with a registry tag (registry/name:version) so Docker knows where to push it." },
      { cmd: 'docker push "$ACR.azurecr.io/portfolio-api:v2"', what: "Uploads the image to Azure. Only changed layers are sent." },
      { cmd: 'az containerapp update -n portfolio-api -g rg-agentic-portfolio --image "$ACR.azurecr.io/portfolio-api:v2"', what: "Rolls out the new version as a new revision; traffic moves once it is healthy." },
      { cmd: "az containerapp revision list -n portfolio-api -g rg-agentic-portfolio -o table", what: "Lists revisions (versions) you can roll back to." },
      { cmd: "az containerapp logs show -n portfolio-api -g rg-agentic-portfolio --follow", what: "Streams the live logs of the deployed container." },
      { cmd: "az group delete -n rg-agentic-portfolio --yes", what: "Deletes everything in the project so it stops costing money." },
    ],
  },
];
