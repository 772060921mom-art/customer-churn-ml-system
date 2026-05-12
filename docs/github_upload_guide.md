# GitHub Upload Guide

## 1. Prepare the Project

Before uploading, run:

```bash
make test
python scripts/verify_project.py
```

Remove local-only files if they exist:

```text
.venv/
__pycache__/
.ipynb_checkpoints/
```

## 2. Initialize Git

```bash
git init
git add .
git commit -m "Initial customer churn ML system"
```

## 3. Create GitHub Repository

Create a new GitHub repository named:

```text
customer-churn-ml-system
```

Recommended visibility depends on your submission requirements. Use private if the course requires it; use public if this is a portfolio project.

## 4. Connect Remote Repository

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-ml-system.git
git push -u origin main
```

## 5. After Uploading

Check that GitHub shows:

- README rendered correctly.
- Notebooks visible.
- Reports available.
- Tests workflow visible under Actions, if enabled.

## 6. Submission Link

Submit the repository URL:

```text
https://github.com/YOUR_USERNAME/customer-churn-ml-system
```
