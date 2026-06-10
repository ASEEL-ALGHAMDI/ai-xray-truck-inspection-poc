# GitHub Upload Guide

## Recommended Settings

- Repository name: `ai-xray-truck-inspection-poc`
- Visibility: **Private**
- Description: `AI-assisted X-ray truck inspection PoC with digital cargo passport, baseline comparison, alerts, and PDF reporting.`

## Upload using GitHub Website

1. Create a new private repository on GitHub.
2. Do not initialize with README because this repo already includes one.
3. Upload the extracted project files.
4. Commit with this message:

```text
Initial commit: AI X-ray Truck Inspection PoC
```

## Upload using Git CLI

From inside the project folder:

```bash
git init
git add .
git commit -m "Initial commit: AI X-ray Truck Inspection PoC"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/ai-xray-truck-inspection-poc.git
git push -u origin main
```

## After Upload

In GitHub, add these repository topics:

```text
ai
computer-vision
xray
customs
border-control
gradio
poc
inspection
digital-cargo-passport
```
