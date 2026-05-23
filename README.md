# 🧭 Student Path Finder

AI-Powered Career Guidance Web Application  
**KLE GH BCA College, Haveri** | BCA Project 2024-25

## Quick Start

```bash
pip install flask
python app.py
# Open: http://localhost:5000
```

## Default Admin Login
- **Email:** admin@spf.com  
- **Password:** admin123

## Features
- 🎓 Career Guidance — 24 career options across 10th, 12th, Degree levels
- 💬 Community Forum — Post questions, reply to peers
- 🤖 AI Chatbot — Instant career advice (15+ topics)
- ⚙️ Admin Panel — Manage users, careers, posts

## Tech Stack
- **Backend:** Python Flask  
- **Frontend:** HTML5 / CSS3 / JavaScript  
- **Database:** SQLite (auto-created on first run)  
- **Auth:** SHA-256 password hashing + Flask sessions

## File Structure
```
student_path_finder/
├── app.py              # Flask backend (all routes + API)
├── requirements.txt    # pip install flask
├── templates/
│   ├── index.html      # Landing page
│   ├── login.html      # Login page
│   ├── register.html   # Registration page
│   └── dashboard.html  # Main SPA dashboard
└── student_path_finder.db  # SQLite DB (auto-created)
```
