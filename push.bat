@echo off
cd /d "C:\Users\MaribeKL\Documents\Advisor_Assistant"
git config --global user.email "copilot@github.com"
git config --global user.name "Copilot"
git init
git add .
git commit -m "Initial commit: AI academic advisor assistant with Groq LLM integration"
git branch -M main
git remote add origin https://github.com/Kagisho10/Student-Advisor_Assistent.git
git push -u origin main
pause
