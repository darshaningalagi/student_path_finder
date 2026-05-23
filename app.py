from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
import sqlite3, hashlib, os, json, re, pickle
from datetime import datetime, timedelta
from functools import wraps
import bcrypt
import numpy as np
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

# Load trained chatbot model
chatbot_model = None
chatbot_model_path = 'chatbot_model.pkl'

def load_chatbot_model():
    global chatbot_model
    if os.path.exists(chatbot_model_path):
        try:
            with open(chatbot_model_path, 'rb') as f:
                chatbot_model = pickle.load(f)
            print("Chatbot model loaded successfully!")
        except Exception as e:
            print(f"Error loading chatbot model: {e}")
            chatbot_model = None
    return chatbot_model is not None

def get_trained_response(message):
    """Get response from trained TF-IDF model"""
    if chatbot_model is None:
        return None

    try:
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = chatbot_model['vectorizer']
        tfidf_matrix = chatbot_model['tfidf_matrix']
        responses = chatbot_model['responses']
        questions = chatbot_model['questions']

        # Transform the input message
        message_vec = vectorizer.transform([message.lower()])

        # Calculate similarities
        similarities = cosine_similarity(message_vec, tfidf_matrix).flatten()

        # Find best match
        max_idx = np.argmax(similarities)
        max_score = similarities[max_idx]

        # Threshold for valid match
        threshold = 0.3

        if max_score < threshold:
            return "I'm sorry, but that doesn't seem to be related to student career guidance. Please ask questions about career paths, entrance exams, colleges, scholarships, or education options. For example: 'What career options after 12th?' or 'How to prepare for JEE?'"
        else:
            # Return a random response from the matched intent
            return np.random.choice(responses[max_idx])
    except Exception as e:
        print(f"Error in get_trained_response: {e}")
        return None

# Load model on startup
print("Loading chatbot model...")
if load_chatbot_model():
    print("Custom trained chatbot model ready!")
else:
    print("Using fallback responses")

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'spf_enhanced_2024_secure_key')
DB = 'student_path_finder.db'

# Rate limiting
limiter = Limiter(app=app, key_func=get_remote_address, default_limits=["200 per day", "50 per hour"])

def get_db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    db = get_db()
    db.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name VARCHAR(100) NOT NULL,
            email VARCHAR(100) UNIQUE NOT NULL,
            password VARCHAR(255) NOT NULL,
            role TEXT DEFAULT 'user',
            avatar VARCHAR(255) DEFAULT NULL,
            bio TEXT DEFAULT NULL,
            phone VARCHAR(20) DEFAULT NULL,
            location VARCHAR(100) DEFAULT NULL,
            skills TEXT DEFAULT '[]',
            interests TEXT DEFAULT '[]',
            education_level VARCHAR(50) DEFAULT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP DEFAULT NULL,
            is_active INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS careers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            education_level VARCHAR(50) NOT NULL,
            career_option VARCHAR(100) NOT NULL,
            description TEXT,
            icon VARCHAR(10) DEFAULT '🎯',
            category VARCHAR(50),
            salary_range VARCHAR(50) DEFAULT NULL,
            duration VARCHAR(50) DEFAULT NULL,
            entrance_exam VARCHAR(100) DEFAULT NULL,
            skills_required TEXT DEFAULT '[]',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS colleges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name VARCHAR(200) NOT NULL,
            type VARCHAR(50) DEFAULT 'Private',
            location VARCHAR(100) NOT NULL,
            state VARCHAR(50) NOT NULL,
            description TEXT,
            website VARCHAR(255),
            courses_offered TEXT DEFAULT '[]',
            fees_range VARCHAR(50) DEFAULT NULL,
            placement_avg INTEGER DEFAULT NULL,
            nirf_rank INTEGER DEFAULT NULL,
            exams_accepted TEXT DEFAULT '[]',
            facilities TEXT DEFAULT '[]',
            image_url VARCHAR(255) DEFAULT NULL,
            established INTEGER DEFAULT NULL,
            affiliated_to VARCHAR(200) DEFAULT NULL
        );

        CREATE TABLE IF NOT EXISTS scholarships (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name VARCHAR(200) NOT NULL,
            provider VARCHAR(100) NOT NULL,
            eligibility TEXT NOT NULL,
            amount VARCHAR(50) NOT NULL,
            deadline DATE,
            application_link VARCHAR(255),
            category VARCHAR(50),
            education_level VARCHAR(50),
            state VARCHAR(50) DEFAULT NULL,
            requirements TEXT DEFAULT '[]',
            description TEXT,
            is_renewable INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS entrance_exams (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name VARCHAR(100) NOT NULL,
            full_name VARCHAR(200) NOT NULL,
            exam_date DATE,
            application_start DATE,
            application_end DATE,
            eligibility TEXT,
            mode VARCHAR(20) DEFAULT 'Online',
            sections TEXT DEFAULT '[]',
            duration VARCHAR(20) DEFAULT NULL,
            total_marks INTEGER DEFAULT NULL,
            marking_scheme TEXT,
            syllabus TEXT,
            preparation_tips TEXT DEFAULT '[]',
            official_website VARCHAR(255),
            passing_marks INTEGER DEFAULT NULL,
            difficulty VARCHAR(20) DEFAULT 'Medium',
            category VARCHAR(50),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            tags TEXT,
            is_pinned INTEGER DEFAULT 0,
            is_answered INTEGER DEFAULT 0,
            views INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            comment TEXT NOT NULL,
            is_answer INTEGER DEFAULT 0,
            upvotes INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (post_id) REFERENCES posts(id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS chat (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            message TEXT NOT NULL,
            response TEXT NOT NULL,
            rating INTEGER DEFAULT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS bookmarks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_type VARCHAR(20) NOT NULL,
            item_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id),
            UNIQUE(user_id, item_type, item_id)
        );

        CREATE TABLE IF NOT EXISTS quiz_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            quiz_type VARCHAR(50) NOT NULL,
            answers TEXT NOT NULL,
            recommendations TEXT NOT NULL,
            score INTEGER DEFAULT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS mentors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            company VARCHAR(100),
            designation VARCHAR(100),
            experience_years INTEGER DEFAULT 0,
            expertise TEXT DEFAULT '[]',
            linkedin_url VARCHAR(255),
            bio TEXT,
            hourly_rate INTEGER DEFAULT 0,
            is_available INTEGER DEFAULT 1,
            rating DECIMAL(3,2) DEFAULT 0,
            total_sessions INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS mentorship_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mentor_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            scheduled_at TIMESTAMP NOT NULL,
            duration_minutes INTEGER DEFAULT 30,
            status VARCHAR(20) DEFAULT 'scheduled',
            topic VARCHAR(200),
            notes TEXT,
            meeting_link VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (mentor_id) REFERENCES mentors(id),
            FOREIGN KEY (student_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title VARCHAR(200) NOT NULL,
            company VARCHAR(100) NOT NULL,
            location VARCHAR(100),
            job_type VARCHAR(20) DEFAULT 'Full-time',
            description TEXT,
            requirements TEXT DEFAULT '[]',
            salary_range VARCHAR(50),
            apply_link VARCHAR(255),
            posted_by INTEGER,
            category VARCHAR(50),
            skills TEXT DEFAULT '[]',
            deadline DATE,
            is_internship INTEGER DEFAULT 0,
            is_verified INTEGER DEFAULT 0,
            views INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (posted_by) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS resumes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            data TEXT NOT NULL,
            template VARCHAR(20) DEFAULT 'modern',
            is_public INTEGER DEFAULT 0,
            views INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title VARCHAR(200) NOT NULL,
            message TEXT NOT NULL,
            type VARCHAR(20) DEFAULT 'info',
            is_read INTEGER DEFAULT 0,
            link VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS user_activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            action VARCHAR(50) NOT NULL,
            details TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
    ''')

    # Seed careers
    existing = db.execute('SELECT COUNT(*) FROM careers').fetchone()[0]
    if existing == 0:
        careers = [
            ('10th','PCM Stream (Science)','Focus on Physics, Chemistry, Maths. Leads to Engineering, Architecture, Pure Sciences.','Science','Science','3-25 LPA','2 years','JEE Main, JEE Advanced','Physics,Chemistry,Mathematics'),
            ('10th','PCB Stream (Science)','Focus on Physics, Chemistry, Biology. Ideal for Medicine, Pharmacy, Biotechnology.','Science','Science','3-30 LPA','2 years','NEET','Biology,Chemistry,Physics'),
            ('10th','Commerce Stream','Study Accountancy, Economics, Business Studies. Pathway to CA, MBA, Finance.','Commerce','Commerce','3-35 LPA','2 years','CA Foundation, CUET','Accounting,Economics,Business'),
            ('10th','Arts / Humanities','History, Geography, Political Science, Languages. Leads to Law, Journalism, Civil Services.','Arts','Arts','3-30 LPA','2 years','CUET, CLAT','Writing,Communication'),
            ('10th','Vocational Courses (ITI)','Skill-based training in trades like Electrician, Mechanic, Plumber. Quick employment.','Vocational','Vocational','2-8 LPA','1-2 years','','Technical Skills'),
            ('10th','Diploma (Polytechnic)','3-year technical diploma. Lateral entry to Engineering degree.','Technical','Technical','3-12 LPA','3 years','JEE Main','Technical,Engineering'),
            ('12th','B.Tech / B.E. (Engineering)','4-year degree in CS, Mechanical, Civil, ECE, etc. Core technical career path.','Engineering','Engineering','4-30 LPA','4 years','JEE Main, JEE Advanced','Problem Solving,Technical'),
            ('12th','MBBS / BDS (Medical)','5-year medical degree. Requires NEET. Leads to Doctor, Surgeon, Dentist.','Medical','Medical','6-40 LPA','5.5 years','NEET','Biology,Patient Care'),
            ('12th','B.Sc (Science Degree)','3-year undergraduate in Physics, Chemistry, Biology, Math, Computer Science.','Science','Science','3-15 LPA','3 years','','Research,Scientific'),
            ('12th','BCA (Computer Applications)','3-year degree focused on software, programming, databases. Direct into IT sector.','IT','IT','3-18 LPA','3 years','','Programming,Database'),
            ('12th','B.Com (Commerce)','3-year degree in Accounting, Finance, Business. Gateway to CA, MBA, Banking.','Commerce','Commerce','3-20 LPA','3 years','','Accounting,Finance'),
            ('12th','BA (Arts and Humanities)','3-year degree in History, Sociology, Psychology, Literature. Diverse career options.','Arts','Arts','3-15 LPA','3 years','','Writing,Communication'),
            ('12th','B.Pharmacy','4-year course in Pharmaceutical Sciences. Leads to Pharmacist, Drug Research.','Medical','Medical','3-18 LPA','4 years','NEET','Chemistry,Research'),
            ('12th','Law (BA LLB / BBA LLB)','5-year integrated law degree. Leads to Lawyer, Judge, Legal Advisor.','Law','Law','5-30 LPA','5 years','CLAT, AILET','Legal,Communication'),
            ('degree','M.Tech / M.E. (Engineering)','Specialised master degree for engineers. Higher research and industry roles.','Engineering','Engineering','6-35 LPA','2 years','GATE','Research,Technical'),
            ('degree','MBA (Management)','2-year postgraduate business degree. Essential for management and leadership roles.','Management','Management','8-50 LPA','2 years','CAT, XAT, MAT','Leadership,Business'),
            ('degree','MCA (Computer Applications)','2-year master in computer science. Senior developer, analyst, architect roles.','IT','IT','5-25 LPA','2 years','','Programming,System Design'),
            ('degree','M.Sc (Science)','Postgraduate science research. Leads to Professor, Scientist, R and D roles.','Research','Research','4-20 LPA','2 years','','Research,Scientific'),
            ('degree','Civil Services (IAS/IPS/IFS)','UPSC exam. Prestigious government jobs in administration, police, foreign service.','Government','Government','8-20 LPA','1-2 years','UPSC CSE','Administration,Policy'),
            ('degree','Data Science and AI/ML','Specialisation in machine learning, AI, analytics. Very high demand in industry.','Technology','Technology','6-35 LPA','6 months','','Python,Machine Learning'),
            ('degree','Product Management','Combine tech and business to lead product development. High-paying tech roles.','Technology','Technology','10-40 LPA','6 months','','Business,Technology'),
            ('degree','Research and PhD','Doctoral research in any field. Leads to academic or industrial research careers.','Research','Research','4-25 LPA','3-5 years','NET, GATE','Research,Writing'),
        ]
        db.executemany('INSERT INTO careers (education_level, career_option, description, icon, category, salary_range, duration, entrance_exam, skills_required) VALUES (?,?,?,?,?,?,?,?,?)', careers)
    # Seed colleges
    existing_colleges = db.execute('SELECT COUNT(*) FROM colleges').fetchone()[0]
    if existing_colleges == 0:
        colleges = [
            ('IIT Bombay','Private','Mumbai','Maharashtra','Premier engineering institute known for research and placement.','iitb.ac.in','["B.Tech","M.Tech","PhD"]','₹2-3 LPA',25,'JEE Advanced',1,'["Library","Labs","Hostel","Sports"]',1961,'AUT'),
            ('IIT Delhi','Private','New Delhi','Delhi','Top engineering college with excellent industry connections.','iitd.ac.in','["B.Tech","M.Tech","MBA"]','₹2.5-3 LPA',22,'JEE Advanced',2,'["Research","Sports","Cultural"]',1961,'AUT'),
            ('IIT Madras','Private','Chennai','Tamil Nadu','Best IIT for engineering research and innovation.','iitm.ac.in','["B.Tech","M.Tech","PhD"]','₹2-3 LPA',20,'JEE Advanced',3,'["Sports","Clubs","Labs"]',1959,'AUT'),
            ('IIT Kharagpur','Private','Kharagpur','West Bengal','Oldest IIT with strong research culture.','iitkgp.ac.in','["B.Tech","M.Tech","PhD"]','₹2-3 LPA',19,'JEE Advanced',4,'["Research","Sports","Clubs"]',1951,'AUT'),
            ('IIT Kanpur','Private','Kanpur','Uttar Pradesh','Top IIT for engineering and technology.','iitk.ac.in','["B.Tech","M.Tech","PhD"]','₹2-3 LPA',21,'JEE Advanced',5,'["Research","Labs","Sports"]',1959,'AUT'),
            ('IIT Roorkee','Private','Roorkee','Uttarakhand','Oldest engineering college in Asia.','iitr.ac.in','["B.Tech","M.Tech","PhD"]','₹2-3 LPA',18,'JEE Advanced',6,'["Research","Sports","Library"]',1847,'AUT'),
            ('IIT Guwahati','Private','Guwahati','Assam','Top IIT in Northeast India.','iitg.ac.in','["B.Tech","M.Tech","PhD"]','₹2-3 LPA',17,'JEE Advanced',7,'["Sports","Clubs","Labs"]',1994,'AUT'),
            ('AIIMS Delhi','Government','New Delhi','Delhi','Premier medical college of India.','aiims.edu','["MBBS","MD","M.Ch"]','₹2-3 LPA',25,'NEET',1,'["Hospital","Research","Library"]',1956,'DME'),
            ('AIIMS Bhopal','Government','Bhopal','Madhya Pradesh','Premier medical institute in central India.','aiimsbhopal.edu.in','["MBBS","MD","M.Ch"]','₹2-3 LPA',20,'NEET',2,'["Hospital","Research","Library"]',2012,'DME'),
            ('PGIMER Chandigarh','Government','Chandigarh','Chandigarh','Top medical research institute.','pgimer.edu.in','["MD","MS","M.Ch"]','₹2-3 LPA',22,'NEET',3,'["Research","Hospital","Library"]',1962,'DME'),
            ('IIM Ahmedabad','Private','Ahmedabad','Gujarat','Top business school for management studies.','iima.ac.in','["MBA","Executive MBA"]','₹20-25 LPA',30,'CAT',1,'["Campus","Sports","Library"]',1961,'UGC'),
            ('IIM Bangalore','Private','Bangalore','Karnataka','Top IIM for marketing and finance.','iimb.ac.in','["MBA","Executive MBA"]','₹22-28 LPA',28,'CAT',2,'["Campus","Sports","Library"]',1973,'UGC'),
            ('IIM Calcutta','Private','Kolkata','West Bengal','Top IIM for finance and economics.','iimcal.ac.in','["MBA","Executive MBA"]','₹20-26 LPA',26,'CAT',3,'["Campus","Sports","Library"]',1967,'UGC'),
            ('IIM Lucknow','Private','Lucknow','Uttar Pradesh','Top IIM for operations and analytics.','iiml.ac.in','["MBA","Executive MBA"]','₹18-22 LPA',20,'CAT',4,'["Campus","Sports","Library"]',1984,'UGC'),
            ('NIT Trichy','Government','Tiruchirappalli','Tamil Nadu','Top NIT for engineering placements.','nitt.edu','["B.Tech","M.Tech"]','₹15-18 LPA',18,'JEE Main',4,'["Hostel","Sports","Labs"]',1964,'AUT'),
            ('NIT Warangal','Government','Warangal','Telangana','Top NIT for technical education.','nitw.ac.in','["B.Tech","M.Tech"]','₹14-17 LPA',16,'JEE Main',5,'["Hostel","Sports","Labs"]',1949,'AUT'),
            ('NIT Surathkal','Government','Mangalore','Karnataka','Top NIT for engineering placements.','nitk.ac.in','["B.Tech","M.Tech"]','₹15-18 LPA',17,'JEE Main',6,'["Hostel","Sports","Labs"]',1960,'AUT'),
            ('BITS Pilani','Private','Pilani','Rajasthan','Deemed university with excellent placements.','bits-pilani.ac.in','["B.Tech","M.Sc","PhD"]','₹18-22 LPA',22,'BITSAT',5,'["Clubs","Sports","Labs"]',1964,'UGC'),
            ('VIT University','Private','Vellore','Tamil Nadu','Popular private university with high placements.','vit.ac.in','["B.Tech","M.Tech","MBA"]','₹10-15 LPA',15,'VITEEE',1,'["Sports","Clubs","Library"]',1984,'UGC'),
            ('SRM University','Private','Chennai','Tamil Nadu','Top private university for engineering.','srmist.edu.in','["B.Tech","M.Tech","MBA"]','₹8-12 LPA',12,'SRMJEEE',2,'["Sports","Clubs","Library"]',1985,'UGC'),
            ('Manipal University','Private','Manipal','Karnataka','Top private university for medical and engineering.','manipal.edu','["MBBS","B.Tech","MBA"]','₹10-15 LPA',14,'MET',3,'["Sports","Clubs","Hospital"]',1953,'UGC'),
            ('Amrita Vishwa Vidyapeetham','Private','Coimbatore','Tamil Nadu','Top private university for research.','amrita.edu','["B.Tech","M.Tech","PhD"]','₹10-14 LPA',13,'AEEE',4,'["Research","Sports","Library"]',1994,'UGC'),
            ('Christ University','Private','Bangalore','Karnataka','Top university for arts and commerce.','christuniversity.in','["BA","B.Com","MBA"]','₹8-12 LPA',12,'CUET',15,'["Sports","Cultural","Library"]',1969,'UGC'),
            ('Delhi University','Government','New Delhi','Delhi','Historic university with diverse courses.','du.ac.in','["BA","B.Sc","B.Com","MA"]','₹5-8 LPA',8,'CUET',50,'["Clubs","Sports","Library"]',1922,'UGC'),
            ('Jadavpur University','Government','Kolkata','West Bengal','Top research university in India.','jadavpur.edu.in','["B.Tech","B.Sc","M.Tech"]','₹12-15 LPA',15,'JEE Main',6,'["Research","Sports","Cultural"]',1955,'UGC'),
            ('Anna University','Government','Chennai','Tamil Nadu','Top engineering university in Tamil Nadu.','annauniv.edu','["B.Tech","M.Tech"]','₹8-12 LPA',12,'TANCET',7,'["Labs","Sports","Library"]',1978,'UGC'),
            ('University of Hyderabad','Government','Hyderabad','Telangana','Top university for arts and sciences.','uohyd.ac.in','["M.A","M.Sc","PhD"]','₹5-8 LPA',10,'CUET',8,'["Research","Library","Sports"]',1974,'UGC'),
            ('JNU','Government','New Delhi','Delhi','Top university for humanities and social sciences.','jnu.ac.in','["M.A","M.Sc","PhD"]','₹5-8 LPA',9,'CUET',9,'["Research","Library","Cultural"]',1969,'UGC'),
            ('ISI Kolkata','Government','Kolkata','West Bengal','Top institute for statistics.','isical.ac.in','["B.Stat","M.Stat","PhD"]','₹10-15 LPA',18,'ISI Admission',10,'["Research","Library","Labs"]',1931,'AUT'),
            ('NLSIU Bangalore','Government','Bangalore','Karnataka','Top law school in India.','nls.ac.in','["LLB","LLM","PhD"]','₹15-20 LPA',15,'CLAT',11,'["Moot Court","Library","Sports"]',1987,'AUT'),
        ]
        db.executemany('INSERT INTO colleges (name,type,location,state,description,website,courses_offered,fees_range,placement_avg,nirf_rank,exams_accepted,facilities,established,affiliated_to) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', colleges)

    # Seed scholarships
    existing_scholarships = db.execute('SELECT COUNT(*) FROM scholarships').fetchone()[0]
    if existing_scholarships == 0:
        scholarships = [
            ('National Means-cum-Merit Scholarship','Ministry of Education','Class 8 students with 55% marks, family income below ₹3.5 LPA','₹12,000/year','2026-07-31','https://scholarships.gov.in','Merit','10th',None,'["Pass in Class 8 with 55%","Family income below ₹3.5 LPA"]'),
            ('Pre-Matric Scholarships SC','Ministry of SC/ST','SC students Class 1-10, family income below ₹2.5 LPA','₹6,000/year','2026-06-30','https://scholarships.gov.in','SC/ST','10th',None,'["SC Certificate","Income Certificate"]'),
            ('Post-Matric Scholarships','Ministry of SC/ST','SC/ST students Class 11+, family income below ₹2.5 LPA','₹10,000/year','2026-07-15','https://scholarships.gov.in','SC/ST','11th',None,'["Admission confirmation","Income certificate"]'),
            ('Central Sector Scheme','Ministry of Education','Class 12 students with 80%+ marks, family income below ₹8 LPA','₹20,000/year','2026-08-31','https://scholarships.gov.in','Merit','12th',None,'["Class 12 marksheet 80%+","Income certificate"]'),
            ('Tata Trusts Scholarship','Tata Trusts','Students pursuing higher education, family income below ₹4 LPA','₹75,000/year','2026-05-31','https://tatatrusts.org','Need-based','Degree',None,'["Admission letter","Income certificate"]'),
            ('KVPY Fellowship','DST','Science students Class 11 to 1st year BSc, selected through KVPY exam','₹28,000/year','2026-07-31','https://kvpy.iisc.merit','Research','11th',None,'["KVPY selection letter"]'),
            ('IIT Bombay Fellowship','IIT Bombay','Students admitted to IIT Bombay, need-based','Full tuition waiver','2026-06-15','https://iitb.ac.in','Need-based','12th','Maharashtra','["Admission to IIT Bombay","Income proof"]'),
            ('AICTE Pragati Scholarship','AICTE','Girls engineering students, family income below ₹8 LPA','₹50,000/year','2026-07-31','https://scholarships.gov.in','Gender-based','12th',None,'["Engineering admission","Girls only"]'),
            ('Sitaram Jindal Scholarship','Sitaram Jindal Foundation','Class 11+ students, family income below ₹2.5 LPA','₹30,000/year','2026-06-30','https://sitaramjindalfoundation.org','Need-based','11th',None,'["Income certificate","Marksheet"]'),
            ('Foundation For Excellence','FFE','Indian students in engineering/medical, family income below ₹6 LPA','₹50,000/year','2026-05-31','https://ffe.org','Merit','12th',None,'["Admission letter","Income certificate"]'),
            ('HDFC Bank Parivartan','HDFC Bank CSR','Students pursuing undergraduate, family income below ₹2.5 LPA','₹50,000/year','2026-06-30','https://hdfcbank.com','Need-based','12th',None,'["Income certificate","Admission letter"]'),
            ('Kotak Kanya Scholarship','Kotak Mahindra Group','Girl students who have passed Class 12, family income below ₹3.2 LPA','₹1.5 lakh/year','2026-07-31','https://kotakkanya.com','Gender-based','12th',None,'["Girl student","Class 12 marksheet","Income certificate"]'),
            ('Aga Khan Foundation Scholarship','Aga Khan Foundation','Students with good academic record, family income below ₹1.2 LPA','₹75,000/year','2026-06-30','https://agakhanfoundation.org','Need-based','Degree',None,'["Academic record","Income certificate","Admission letter"]'),
            ('Narotam Sekhri Scholarship','Narotam Sekhri Foundation','Graduate students with 60%+ marks, family income below ₹6 LPA','₹1 lakh/year','2026-05-31','https://nsfoundation.org.in','Merit','Degree',None,'["Graduate with 60%+","Income certificate"]'),
            ('Raman Muthukrishnan Scholarship','Raman Muthukrishnan Trust','Meritorious students from Tamil Nadu, Class 12 with 90%+','₹25,000/year','2026-06-30','https://rmtrust.in','Merit','12th','Tamil Nadu','["Class 12 marksheet 90%+","Tamil Nadu residence"]'),
            ('Pre-Matric Scholarships OBC','Ministry of Social Justice','OBC students Class 1-10, family income below ₹2.5 LPA','₹6,000/year','2026-06-30','https://scholarships.gov.in','OBC','10th',None,'["OBC Certificate","Income Certificate"]'),
            ('Post-Matric Scholarships OBC','Ministry of Social Justice','OBC students Class 11+, family income below ₹2.5 LPA','₹8,000/year','2026-07-15','https://scholarships.gov.in','OBC','11th',None,'["OBC Certificate","Income Certificate"]'),
            ('PM YASASVI Scholarship','Ministry of Education','OBC, EBC, DNT students Class 9-12, family income below ₹2.5 LPA','₹75,000/year','2026-08-31','https://scholarships.gov.in','OBC','10th',None,'["OBC/EBC/DNT certificate","Income certificate"]'),
            ('NIOS Scholarship','NIOS','NIOS students with 55%+ marks, family income below ₹2 LPA','₹10,000/year','2026-07-31','https://nios.ac.in','Merit','10th',None,'["NIOS enrollment","Income certificate"]'),
            ('Commonwealth Scholarship','Commonwealth Scholarship Commission','Indian students for Masters in UK, minimum 60% marks','₹15 lakh/year','2026-12-31','https://cscuk.dfid.gov.uk','Merit','Degree',None,'["60% marks in graduation","Admission to UK university"]'),
            ('Fulbright Scholarship','US Embassy','Indian students for graduate studies in USA','Full tuition + stipend','2026-08-31','https://fulbrightindia.org','Merit','Degree',None,'["Admission to US university","GRE/GMAT scores"]'),
            ('Cheveners Scholarship','UK Government','Indian students for Masters in UK, leadership potential','Full tuition + living expenses','2026-11-30','https://chevening.org','Merit','Degree',None,'["Leadership experience","Admission to UK university"]'),
            ('Eaton Memorial Scholarship','Eaton Foundation','Engineering students, family income below ₹4 LPA','₹40,000/year','2026-06-30','https://eaton.com','Need-based','12th',None,'["Engineering admission","Income certificate"]'),
            ('Atal Scholarship','Atal Foundation','Students pursuing vocational courses, family income below ₹3 LPA','₹20,000/year','2026-07-31','https://atalfoundation.org','Need-based','12th',None,'["Vocational course enrollment","Income certificate"]'),
        ]
        db.executemany('INSERT INTO scholarships (name,provider,eligibility,amount,deadline,application_link,category,education_level,state,requirements) VALUES (?,?,?,?,?,?,?,?,?,?)', scholarships)

    # Seed entrance exams
    existing_exams = db.execute('SELECT COUNT(*) FROM entrance_exams').fetchone()[0]
    if existing_exams == 0:
        exams = [
            ('JEE Main','Joint Entrance Examination Main','2026-04-01','2025-11-01','2025-12-31','Class 12 appearing/passed','Online',json.dumps(['Physics','Chemistry','Mathematics']),'3 hours','300','+4 for correct, -1 for wrong','Complete syllabus of Class 11-12 Physics, Chemistry, Mathematics',json.dumps(['Start preparation early','Focus on NCERT','Practice mock tests','Join test series']),'https://jeemain.nta.nic.in',90,'Hard','Engineering'),
            ('JEE Advanced','Joint Entrance Examination Advanced','2026-06-01','2026-04-01','2026-05-31','Top 2.5 lakh JEE Main rankers','Online',json.dumps(['Physics','Chemistry','Mathematics']),'3 hours each paper','372','+4 for correct, -1 for wrong','Advanced topics in Physics, Chemistry, Mathematics',json.dumps(['Solve previous year papers','Focus on conceptual clarity','Time management']),'https://jeeadv.ac.in',90,'Very Hard','Engineering'),
            ('NEET','National Eligibility cum Entrance Test','2026-05-01','2025-12-01','2026-03-31','Class 12 with Physics, Chemistry, Biology','Offline (OMR)',json.dumps(['Physics','Chemistry','Biology']),'3 hours 20 mins','720','+4 for correct, -1 for wrong','Complete Class 11-12 PCB syllabus',json.dumps(['NCERT is key','Diagram practice','Mock tests','Time management']),'https://neet.nta.nic.in',50,'Hard','Medical'),
            ('CAT','Common Admission Test','2026-11-30','2026-08-01','2026-09-30','Graduate in any discipline with 50%','Online',json.dumps(['VARC','DILR','QA']),'2 hours','300','+3 for correct, -1 for wrong','Quantitative, Verbal, Data Interpretation',json.dumps(['Read extensively','Practice arithmetic','Take mock tests']),'https://iimcat.ac.in',50,'Hard','Management'),
            ('UPSC CSE','Union Public Service Commission Civil Services','2026-06-01','2026-02-01','2026-03-01','Graduate in any discipline','Offline',json.dumps(['GS I','GS II','GS III','GS IV','Essay','Optional']),'2 hours each (Prelims)','400 (Prelims)','0.33 negative (Prelims)','Indian History, Geography, Polity, Economy, Current Affairs',json.dumps(['Start with NCERTs','Make notes','Follow current affairs','Practice answer writing']),'https://upsc.gov.in',50,'Very Hard','Government'),
            ('CLAT','Common Law Admission Test','2026-05-01','2025-12-01','2026-03-31','Class 12 with 45% (40% for SC/ST)','Online',json.dumps(['English','GK','Legal Reasoning','Logical Reasoning','Quantitative']),'2 hours','120','+1 for correct, -0.25 for wrong','English, GK, Legal Aptitude, Logic, Math',json.dumps(['Read newspapers daily','Practice legal reasoning','Solve past papers']),'https://consortiumofnlus.ac.in',45,'Medium','Law'),
            ('GATE','Graduate Aptitude Test in Engineering','2022026-02-01','2025-09-01','2025-10-31','Final year/passed B.Tech','Online',json.dumps(['Engineering Mathematics','General Aptitude','Subject Paper']),'3 hours','100','+1 for correct, -0.33 for wrong','Core engineering subjects',json.dumps(['Know syllabus thoroughly','Solve previous papers','Join test series']),'https://gate.iitk.ac.in',50,'Hard','Engineering'),
            ('NATA','National Aptitude Test in Architecture','2026-06-01','2026-03-01','2026-05-15','Class 12 with Mathematics','Online+Drawing',json.dumps(['Drawing','General Aptitude','Mathematics']),'3 hours','200','+2 for correct','Drawing, General Aptitude, Mathematics',json.dumps(['Practice sketching','Learn basic design principles','Time management for drawing']),'https://nata.nta.nic.in',50,'Medium','Architecture'),
        ]
        db.executemany('INSERT INTO entrance_exams (name,full_name,exam_date,application_start,application_end,eligibility,mode,sections,duration,total_marks,marking_scheme,syllabus,preparation_tips,official_website,passing_marks,difficulty,category) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', exams)

    # Default admin
    pw = bcrypt.hashpw('admin123'.encode(), bcrypt.gensalt()).decode()
    try:
        db.execute("INSERT INTO users (name,email,password,role) VALUES (?,?,?,?)", ('Admin', 'admin@spf.com', pw, 'admin'))
    except: pass

    db.commit()
    db.close()

# ─── AUTH HELPERS ─────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.is_json:
                return jsonify({'error': 'Login required'}), 401
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get('role') != 'admin':
            if request.is_json:
                return jsonify({'error': 'Admin access required'}), 403
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated

def hash_pw(pw): return hashlib.sha256(pw.encode()).hexdigest()

def log_activity(user_id, action, details=None):
    try:
        db = get_db()
        db.execute('INSERT INTO user_activity (user_id, action, details) VALUES (?,?,?)',
                   (user_id, action, details))
        db.commit()
        db.close()
    except: pass

def create_notification(user_id, title, message, notif_type='info', link=None):
    try:
        db = get_db()
        db.execute('INSERT INTO notifications (user_id, title, message, type, link) VALUES (?,?,?,?,?)',
                   (user_id, title, message, notif_type, link))
        db.commit()
        db.close()
    except: pass

def validate_email(email):
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

# ─── AUTH ROUTES ─────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Invalid request'}), 400

        email = data.get('email', '').strip().lower()
        password = data.get('password', '')

        if not email or not password:
            return jsonify({'success': False, 'error': 'Email and password required'}), 400

        if not validate_email(email):
            return jsonify({'success': False, 'error': 'Invalid email format'}), 400

        db = get_db()
        user = db.execute('SELECT * FROM users WHERE email=?', (email,)).fetchone()

        if user:
            # Try bcrypt first, fallback to old SHA256
            stored_pw = user['password']
            if stored_pw.startswith('$2b$') or stored_pw.startswith('$2a$'):
                if bcrypt.checkpw(password.encode(), stored_pw.encode()):
                    session['user_id'] = user['id']
                    session['user_name'] = user['name']
                    session['role'] = user['role']
                    db.execute('UPDATE users SET last_login=? WHERE id=?', (datetime.now(), user['id']))
                    db.commit()
                    db.close()
                    log_activity(user['id'], 'login', f'Login from {request.remote_addr}')
                    return jsonify({'success': True, 'role': user['role'], 'name': user['name']})
            else:
                # Legacy SHA256 check
                if hash_pw(password) == stored_pw:
                    # Upgrade to bcrypt
                    new_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
                    db.execute('UPDATE users SET password=? WHERE id=?', (new_hash, user['id']))
                    session['user_id'] = user['id']
                    session['user_name'] = user['name']
                    session['role'] = user['role']
                    db.execute('UPDATE users SET last_login=? WHERE id=?', (datetime.now(), user['id']))
                    db.commit()
                    db.close()
                    log_activity(user['id'], 'login', f'Login from {request.remote_addr} (upgraded)')
                    return jsonify({'success': True, 'role': user['role'], 'name': user['name']})

        db.close()
        return jsonify({'success': False, 'error': 'Invalid credentials'})
    return render_template('login.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Invalid request'}), 400

        name = data.get('name', '').strip()
        email = data.get('email', '').strip().lower()
        password = data.get('password', '')

        if not name or len(name) < 2:
            return jsonify({'success': False, 'error': 'Name must be at least 2 characters'}), 400

        if not validate_email(email):
            return jsonify({'success': False, 'error': 'Invalid email format'}), 400

        if not password or len(password) < 6:
            return jsonify({'success': False, 'error': 'Password must be at least 6 characters'}), 400

        db = get_db()
        try:
            pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
            db.execute('INSERT INTO users (name,email,password) VALUES (?,?,?)',
                       (name, email, pw_hash))
            db.commit()
            user_id = db.lastrowid
            db.close()
            log_activity(user_id, 'register', f'Registration from {request.remote_addr}')
            return jsonify({'success': True})
        except sqlite3.IntegrityError:
            db.close()
            return jsonify({'success': False, 'error': 'Email already registered'})
    return render_template('register.html')

@app.route('/logout')
def logout():
    user_id = session.get('user_id')
    if user_id:
        log_activity(user_id, 'logout')
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    db = get_db()
    user = db.execute('SELECT * FROM users WHERE id=?', (session['user_id'],)).fetchone()
    db.close()
    return render_template('dashboard.html',
                           user_name=session['user_name'], role=session['role'],
                           user=user)

@app.route('/profile', methods=['GET','POST'])
@login_required
def profile():
    db = get_db()
    if request.method == 'POST':
        data = request.get_json()
        db.execute('''UPDATE users SET name=?, bio=?, phone=?, location=?,
                     skills=?, interests=?, education_level=? WHERE id=?''',
                   (data.get('name'), data.get('bio'), data.get('phone'),
                    data.get('location'), json.dumps(data.get('skills', [])),
                    json.dumps(data.get('interests', [])), data.get('education_level'),
                    session['user_id']))
        db.commit()
        session['user_name'] = data.get('name')
        db.close()
        return jsonify({'success': True})

    user = db.execute('SELECT * FROM users WHERE id=?', (session['user_id'],)).fetchone()
    db.close()
    return render_template('profile.html', user=user)

# ─── CAREERS API ─────────────────────────────────────────────────────────

@app.route('/api/careers')
def get_careers():
    level = request.args.get('level', '10th')
    category = request.args.get('category')
    search = request.args.get('search')

    db = get_db()
    query = 'SELECT * FROM careers WHERE education_level=?'
    params = [level]

    if category:
        query += ' AND category=?'
        params.append(category)
    if search:
        query += ' AND (career_option LIKE ? OR description LIKE ?)'
        params.extend([f'%{search}%', f'%{search}%'])

    rows = db.execute(query + ' ORDER BY id', params).fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/careers/all')
@login_required
def all_careers():
    db = get_db()
    rows = db.execute('SELECT * FROM careers ORDER BY education_level, id').fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/careers/<int:cid>')
def get_career(cid):
    db = get_db()
    career = db.execute('SELECT * FROM careers WHERE id=?', (cid,)).fetchone()
    db.close()
    if career:
        return jsonify(dict(career))
    return jsonify({'error': 'Career not found'}), 404

@app.route('/api/careers/add', methods=['POST'])
@login_required
@admin_required
def add_career():
    d = request.get_json()
    if not d.get('career_option') or not d.get('education_level'):
        return jsonify({'success': False, 'error': 'Missing required fields'}), 400

    db = get_db()
    db.execute('''INSERT INTO careers (education_level,career_option,description,icon,category,salary_range,duration,entrance_exam,skills_required)
                 VALUES (?,?,?,?,?,?,?,?,?)''',
               (d['education_level'], d['career_option'], d.get('description', ''),
                d.get('icon', '🎯'), d.get('category', ''), d.get('salary_range'),
                d.get('duration'), d.get('entrance_exam'), json.dumps(d.get('skills_required', []))))
    db.commit()
    db.close()
    return jsonify({'success': True})

@app.route('/api/careers/delete/<int:cid>', methods=['DELETE'])
@login_required
@admin_required
def delete_career(cid):
    db = get_db()
    db.execute('DELETE FROM careers WHERE id=?', (cid,))
    db.commit()
    db.close()
    return jsonify({'success': True})

# ─── COLLEGES API ─────────────────────────────────────────────────────────

@app.route('/api/colleges')
def get_colleges():
    state = request.args.get('state')
    type_ = request.args.get('type')
    search = request.args.get('search')
    min_fee = request.args.get('min_fee')
    max_fee = request.args.get('max_fee')
    exam = request.args.get('exam')
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 12))

    db = get_db()
    query = 'SELECT * FROM colleges WHERE 1=1'
    params = []

    if state:
        query += ' AND state=?'
        params.append(state)
    if type_:
        query += ' AND type=?'
        params.append(type_)
    if search:
        query += ' AND (name LIKE ? OR location LIKE ?)'
        params.extend([f'%{search}%', f'%{search}%'])
    if exam:
        query += ' AND exams_accepted LIKE ?'
        params.append(f'%{exam}%')

    if min_fee:
        query += ' AND CAST(fees_range AS INTEGER) >= ?'
        params.append(int(min_fee))
    if max_fee:
        query += ' AND CAST(fees_range AS INTEGER) <= ?'
        params.append(int(max_fee))

    query += ' ORDER BY CASE WHEN nirf_rank IS NULL THEN 1 ELSE 0 END, nirf_rank, name'

    # Pagination
    total = db.execute(query.replace('SELECT *', 'SELECT COUNT(*)'), params).fetchone()[0]
    offset = (page - 1) * per_page
    rows = db.execute(query + f' LIMIT {per_page} OFFSET {offset}', params).fetchall()

    # Add bookmarked status if logged in
    colleges_list = []
    if 'user_id' in session:
        bookmarks = db.execute('SELECT item_id FROM bookmarks WHERE user_id=? AND item_type=?',
                              (session['user_id'], 'college')).fetchall()
        bookmarked_ids = {b['item_id'] for b in bookmarks}
        for r in rows:
            c = dict(r)
            c['bookmarked'] = c['id'] in bookmarked_ids
            colleges_list.append(c)
    else:
        colleges_list = [dict(r) for r in rows]

    db.close()

    return jsonify({
        'colleges': colleges_list,
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })

@app.route('/api/colleges/<int:cid>')
def get_college(cid):
    db = get_db()
    college = db.execute('SELECT * FROM colleges WHERE id=?', (cid,)).fetchone()
    db.close()
    if college:
        return jsonify(dict(college))
    return jsonify({'error': 'College not found'}), 404

@app.route('/api/colleges/states')
def get_states():
    db = get_db()
    states = db.execute('SELECT DISTINCT state FROM colleges ORDER BY state').fetchall()
    db.close()
    return jsonify([s['state'] for s in states])

# ─── SCHOLARSHIPS API ─────────────────────────────────────────────────────

@app.route('/api/scholarships')
def get_scholarships():
    category = request.args.get('category')
    level = request.args.get('level')
    search = request.args.get('search')
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 12))

    db = get_db()
    query = 'SELECT * FROM scholarships WHERE 1=1'
    params = []

    if category:
        query += ' AND category=?'
        params.append(category)
    if level:
        query += ' AND education_level=?'
        params.append(level)
    if search:
        query += ' AND (name LIKE ? OR provider LIKE ? OR eligibility LIKE ?)'
        params.extend([f'%{search}%', f'%{search}%', f'%{search}%'])

    query += ' ORDER BY deadline'

    total = db.execute(query.replace('SELECT *', 'SELECT COUNT(*)'), params).fetchone()[0]
    offset = (page - 1) * per_page
    rows = db.execute(query + f' LIMIT {per_page} OFFSET {offset}', params).fetchall()

    # Add bookmarked status if logged in
    scholarships_list = []
    if 'user_id' in session:
        bookmarks = db.execute('SELECT item_id FROM bookmarks WHERE user_id=? AND item_type=?',
                              (session['user_id'], 'scholarship')).fetchall()
        bookmarked_ids = {b['item_id'] for b in bookmarks}
        for r in rows:
            s = dict(r)
            s['bookmarked'] = s['id'] in bookmarked_ids
            scholarships_list.append(s)
    else:
        scholarships_list = [dict(r) for r in rows]

    db.close()

    return jsonify({
        'scholarships': scholarships_list,
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })

@app.route('/api/scholarships/<int:sid>')
def get_scholarship(sid):
    db = get_db()
    scholarship = db.execute('SELECT * FROM scholarships WHERE id=?', (sid,)).fetchone()
    db.close()
    if scholarship:
        return jsonify(dict(scholarship))
    return jsonify({'error': 'Scholarship not found'}), 404

# ─── ENTRANCE EXAMS API ─────────────────────────────────────────────────────────

@app.route('/api/exams')
def get_exams():
    category = request.args.get('category')
    search = request.args.get('search')

    db = get_db()
    query = 'SELECT * FROM entrance_exams WHERE 1=1'
    params = []

    if category:
        query += ' AND category=?'
        params.append(category)
    if search:
        query += ' AND (name LIKE ? OR full_name LIKE ?)'
        params.extend([f'%{search}%', f'%{search}%'])

    rows = db.execute(query + ' ORDER BY exam_date', params).fetchall()

    # Add bookmarked status if logged in
    exams_list = []
    if 'user_id' in session:
        bookmarks = db.execute('SELECT item_id FROM bookmarks WHERE user_id=? AND item_type=?',
                              (session['user_id'], 'exam')).fetchall()
        bookmarked_ids = {b['item_id'] for b in bookmarks}
        for r in rows:
            e = dict(r)
            e['bookmarked'] = e['id'] in bookmarked_ids
            exams_list.append(e)
    else:
        exams_list = [dict(r) for r in rows]

    db.close()
    return jsonify(exams_list)

@app.route('/api/exams/<int:eid>')
def get_exam(eid):
    db = get_db()
    exam = db.execute('SELECT * FROM entrance_exams WHERE id=?', (eid,)).fetchone()
    db.close()
    if exam:
        return jsonify(dict(exam))
    return jsonify({'error': 'Exam not found'}), 404

# ─── QUIZ API ───────────────────────────────────────────────────────────────

@app.route('/api/quiz', methods=['POST'])
def submit_quiz():
    data = request.get_json()
    user_id = session.get('user_id')

    # Support both old format (answers) and new format (direct fields)
    answers = data.get('answers', data)
    education = answers.get('education', '10th')
    interests = answers.get('interests', [])
    skills = answers.get('skills', [])
    salary = answers.get('salary', 'medium')

    recommendations = []

    db = get_db()

    # Build dynamic query based on interests and skills
    conditions = []
    params = []

    if 'science' in interests or 'technology' in interests:
        conditions.append("category IN ('Science','Technical','IT','Engineering')")
    if 'commerce' in interests or 'business' in interests:
        conditions.append("category IN ('Commerce','Finance')")
    if 'arts' in interests or 'creative' in interests:
        conditions.append("category IN ('Arts','Law','Creative')")
    if 'medical' in interests or 'health' in interests:
        conditions.append("category IN ('Medical','Healthcare')")
    if 'government' in interests or 'service' in interests:
        conditions.append("category='Government'")

    # Filter by education level
    if education == '10th':
        conditions.append("education_level='10th'")
    elif education == '12th':
        conditions.append("education_level='12th'")
    else:
        conditions.append("education_level='degree'")

    # Build query
    if conditions:
        query = "SELECT * FROM careers WHERE " + " AND ".join(conditions) + " LIMIT 8"
    else:
        query = "SELECT * FROM careers LIMIT 8"

    recommendations = db.execute(query, params).fetchall()

    # If no results, get default based on education level
    if not recommendations:
        recommendations = db.execute("SELECT * FROM careers WHERE education_level=? LIMIT 8", (education,)).fetchall()

    # Save quiz result if logged in
    if user_id:
        db.execute('INSERT INTO quiz_results (user_id, quiz_type, answers, recommendations, score) VALUES (?,?,?,?,?)',
                   (user_id, 'career', json.dumps(answers), json.dumps([dict(r) for r in recommendations]), len(recommendations)))
        db.commit()

    db.close()
    return jsonify({'recommendations': [dict(r) for r in recommendations]})

# ─── BOOKMARKS API ─────────────────────────────────────────────────────────

@app.route('/api/bookmarks')
@login_required
def get_bookmarks():
    db = get_db()
    bookmarks = db.execute('''SELECT b.*, c.career_option, cl.name as college_name, s.name as scholarship_name
                             FROM bookmarks b
                             LEFT JOIN careers c ON b.item_type='career' AND b.item_id=c.id
                             LEFT JOIN colleges cl ON b.item_type='college' AND b.item_id=cl.id
                             LEFT JOIN scholarships s ON b.item_type='scholarship' AND b.item_id=s.id
                             WHERE b.user_id=? ORDER BY b.created_at DESC''',
                             (session['user_id'],)).fetchall()
    db.close()
    return jsonify([dict(b) for b in bookmarks])

@app.route('/api/bookmarks/<item_type>/<int:item_id>', methods=['POST', 'DELETE'])
@login_required
def toggle_bookmark(item_type, item_id):
    if request.method == 'POST':
        db = get_db()
        try:
            db.execute('INSERT INTO bookmarks (user_id, item_type, item_id) VALUES (?,?,?)',
                       (session['user_id'], item_type, item_id))
            db.commit()
            db.close()
            return jsonify({'success': True, 'bookmarked': True})
        except sqlite3.IntegrityError:
            db.close()
            return jsonify({'success': True, 'bookmarked': False})
    else:
        db = get_db()
        db.execute('DELETE FROM bookmarks WHERE user_id=? AND item_type=? AND item_id=?',
                   (session['user_id'], item_type, item_id))
        db.commit()
        db.close()
        return jsonify({'success': True, 'bookmarked': False})

@app.route('/api/bookmarks/check/<item_type>/<int:item_id>')
@login_required
def check_bookmark(item_type, item_id):
    db = get_db()
    exists = db.execute('SELECT id FROM bookmarks WHERE user_id=? AND item_type=? AND item_id=?',
                        (session['user_id'], item_type, item_id)).fetchone()
    db.close()
    return jsonify({'bookmarked': exists is not None})

# ─── COMMUNITY API ────────────────────────────────────────────────────────

@app.route('/api/posts')
def get_posts():
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 10))
    tag = request.args.get('tag')
    search = request.args.get('search')

    db = get_db()
    query = '''SELECT p.*, u.name as author, u.avatar as author_avatar,
               (SELECT COUNT(*) FROM comments WHERE post_id=p.id) as comment_count
               FROM posts p JOIN users u ON p.user_id=u.id WHERE 1=1'''
    params = []

    if tag:
        query += ' AND p.tags LIKE ?'
        params.append(f'%{tag}%')
    if search:
        query += ' AND (p.question LIKE ? OR p.tags LIKE ?)'
        params.extend([f'%{search}%', f'%{search}%'])

    query += ' ORDER BY p.is_pinned DESC, p.created_at DESC'

    total = db.execute(query.replace('SELECT p.*, u.name as author, u.avatar as author_avatar, (SELECT COUNT(*) FROM comments WHERE post_id=p.id) as comment_count', 'SELECT COUNT(*)'), params).fetchone()[0]
    offset = (page - 1) * per_page
    posts = db.execute(query + f' LIMIT {per_page} OFFSET {offset}', params).fetchall()
    db.close()

    return jsonify({
        'posts': [dict(p) for p in posts],
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })

@app.route('/api/posts', methods=['POST'])
@login_required
def create_post():
    d = request.get_json()
    if not d.get('question') or len(d['question']) < 10:
        return jsonify({'success': False, 'error': 'Question must be at least 10 characters'}), 400

    db = get_db()
    cursor = db.execute('INSERT INTO posts (user_id,question,tags) VALUES (?,?,?)',
               (session['user_id'], d['question'], d.get('tags','')))
    post_id = cursor.lastrowid
    db.commit()
    db.close()
    log_activity(session['user_id'], 'create_post', d.get('question')[:50])
    create_notification(session['user_id'], 'Question Posted', 'Your question has been posted successfully!', 'success', f'/dashboard?panel=forum')
    return jsonify({'success': True})

@app.route('/api/posts/<int:pid>/comments')
def get_comments(pid):
    db = get_db()
    # Increment views
    db.execute('UPDATE posts SET views=views+1 WHERE id=?', (pid,))
    db.commit()

    comments = db.execute('''SELECT c.*, u.name as author, u.avatar as author_avatar FROM comments c
                              JOIN users u ON c.user_id=u.id
                              WHERE c.post_id=? ORDER BY c.is_answer DESC, c.created_at ASC''', (pid,)).fetchall()
    db.close()
    return jsonify([dict(c) for c in comments])

@app.route('/api/posts/<int:pid>/comments', methods=['POST'])
@login_required
def add_comment(pid):
    d = request.get_json()
    if not d.get('comment') or len(d['comment']) < 3:
        return jsonify({'success': False, 'error': 'Comment too short'}), 400

    db = get_db()
    # Get post author before inserting comment
    post = db.execute('SELECT user_id FROM posts WHERE id=?', (pid,)).fetchone()
    user = db.execute('SELECT name FROM users WHERE id=?', (session['user_id'],)).fetchone()

    db.execute('INSERT INTO comments (post_id,user_id,comment,is_answer) VALUES (?,?,?,?)',
               (pid, session['user_id'], d['comment'], d.get('is_answer', 0)))

    # Mark post as answered if marked as answer
    if d.get('is_answer'):
        db.execute('UPDATE posts SET is_answered=1 WHERE id=?', (pid,))

    db.commit()

    # Notify post author about new comment
    if post and post['user_id'] != session['user_id']:
        create_notification(post['user_id'], 'New Comment', f'{user["name"]} commented on your post', 'info', f'/dashboard?panel=forum')

    db.close()
    return jsonify({'success': True})

@app.route('/api/posts/<int:pid>', methods=['DELETE'])
@login_required
@admin_required
def delete_post(pid):
    db = get_db()
    db.execute('DELETE FROM comments WHERE post_id=?', (pid,))
    db.execute('DELETE FROM posts WHERE id=?', (pid,))
    db.commit()
    db.close()
    return jsonify({'success': True})

@app.route('/api/posts/<int:pid>/upvote', methods=['POST'])
@login_required
def upvote_comment(pid):
    db = get_db()
    db.execute('UPDATE comments SET upvotes=upvotes+1 WHERE id=?', (pid,))
    db.commit()
    db.close()
    return jsonify({'success': True})

# ─── CHATBOT API ─────────────────────────────────────────────────────────

@app.route('/api/chat', methods=['POST'])
@limiter.limit("10 per minute")
def chat():
    d = request.get_json()
    user_msg = d.get('message','')
    history = d.get('history', [])

    if not user_msg:
        return jsonify({'error': 'Message required'}), 400

    response = None
    out_of_scope = False

    # First, try custom trained model (TF-IDF based)
    if chatbot_model is not None:
        response = get_trained_response(user_msg)
        if response and "I'm sorry" in response:
            out_of_scope = True
            response = None  # Mark as out of scope, try other methods

    # Second, try AI chatbot if API key is configured
    if not response:
        ai_response = try_ai_chat(user_msg, history)
        if ai_response:
            response = ai_response
            # Check if AI also indicates out of scope
            if any(word in ai_response.lower() for word in ["not related", "can't help", "outside"]):
                out_of_scope = True
                response = None

    # Third, fall back to rule-based
    if not response:
        # If marked out of scope, return error message
        if out_of_scope:
            response = "ERROR: Please ask career-related questions only. I'm here to help with career guidance, education paths, entrance exams, and job opportunities. For example: 'What career options after 12th?' or 'How to prepare for JEE?'"
        else:
            response = get_career_response(user_msg, history)

    # Save to DB if logged in
    if session.get('user_id'):
        db = get_db()
        db.execute('INSERT INTO chat (user_id,message,response) VALUES (?,?,?)',
                   (session['user_id'], user_msg, response))
        db.commit()
        db.close()

    return jsonify({'response': response})

def try_ai_chat(message, history):
    """Try AI-powered response using Anthropic API"""
    api_key = os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        return None

    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

        # Build conversation context
        system_prompt = """You are a knowledgeable career guidance AI assistant for Indian students.
You help users explore career options after 10th, 12th, and graduation.
You provide information about:
- Career paths based on education level (10th, 12th, degree)
- Streams after 10th: Science (PCM/PCB), Commerce, Arts, Vocational
- Professional courses: Engineering, Medical, Law, CA, MBA, etc.
- Entrance exams: JEE, NEET, CAT, CLAT, UPSC, etc.
- College admissions, scholarships, and career opportunities
- Salary expectations and career growth in various fields

Provide clear, helpful, and accurate information. Be encouraging and supportive.
If you don't know something specific, say so honestly."""

        # Build messages with history for context
        messages = [{"role": "user", "content": message}]

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=system_prompt,
            messages=messages
        )

        return response.content[0].text
    except Exception as e:
        print(f"AI Chat error: {e}")
        return None

def get_career_response(msg, history):
    msg_lower = msg.lower()

    # Greeting
    if any(w in msg_lower for w in ['hello','hi','hey','helo','namaste','hey there']):
        return "Hello! 👋 I'm your Student Path Finder AI Assistant. I'm here to help you explore career options after 10th, 12th, or graduation. What would you like to know today?"

    # 10th related
    if '10th' in msg_lower or 'class 10' in msg_lower or 'after 10' in msg_lower:
        return "After 10th, you can choose Science (PCM or PCB), Commerce, or Arts/Humanities streams. You can also opt for Vocational/ITI courses or a Polytechnic Diploma. Your choice should align with your interests — Science for Engineering/Medical, Commerce for Finance/Business, and Arts for Law/Civil Services. Would you like detailed info on any of these?"

    # 12th science
    if ('12th' in msg_lower or 'after 12' in msg_lower or 'class 12' in msg_lower) and ('science' in msg_lower or 'pcm' in msg_lower):
        return "After 12th Science (PCM), top options include B.Tech/B.E. (via JEE), B.Sc., BCA, B.Arch., and B.Pharmacy. For PCB students, MBBS (via NEET), BDS, B.Sc. Nursing, and Biotechnology are excellent paths. Engineering and medical remain the most sought-after options in India. Which stream are you in?"

    # 12th commerce
    if ('12th' in msg_lower or 'after 12' in msg_lower) and ('commerce' in msg_lower or 'account' in msg_lower):
        return "After 12th Commerce, pursue B.Com, BBA, BAF, or CA Foundation. These lead to careers in Accounting, Banking, Finance, and Business Management. Companies hire commerce graduates for Finance Analyst, Tax Consultant, Bank PO, and MBA positions. 📊"

    # Degree related
    if any(w in msg_lower for w in ['after degree','after graduation','btech','bca graduate','bcom graduate','bsc graduate']):
        return "After graduation, popular paths include MBA (management), M.Tech/MCA (technical), M.Sc. (research), Civil Services (UPSC), Data Science/AI specialisation, and Product Management. Choosing the right path depends on your undergrad stream and long-term goals. Would you like to explore any specific option?"

    # Engineering
    if any(w in msg_lower for w in ['engineering','btech','jee','iit','nit']):
        return "Engineering is a 4-year B.Tech/B.E. degree with branches like Computer Science, Mechanical, Civil, ECE, and more. Top entrance exams are JEE Main and JEE Advanced for IITs/NITs. CS Engineering currently has the highest demand. After B.Tech, you can pursue M.Tech, MBA, or directly join the IT/Core industry. 🔧"

    # Medical
    if any(w in msg_lower for w in ['medical','mbbs','neet','doctor','bds']):
        return "MBBS is the primary medical degree in India, requiring NEET qualification. It's a 5.5-year program (including internship). Other options include BDS (Dentistry), B.Pharmacy, BAMS (Ayurveda), and B.Sc. Nursing. NEET scores determine admission to government and private medical colleges. 🏥"

    # Commerce
    if any(w in msg_lower for w in ['commerce','bcom','ca','chartered','accountant','finance','mba']):
        return "Commerce graduates have excellent career options: Chartered Accountancy (CA) is the gold standard, while MBA opens management roles. B.Com leads to banking, finance, and accounting careers. ICSI (Company Secretary) and CFA are other respected professional qualifications. MBA from top IIMs requires CAT exam. 💰"

    # Arts
    if any(w in msg_lower for w in ['arts','humanities','law','upsc','ias','civil service','journalist']):
        return "Arts students can pursue Law (BA LLB), Journalism, Mass Communication, Psychology, Social Work, or Civil Services (IAS/IPS/IFS). UPSC is one of India's most prestigious career paths. Arts graduates also excel in Literature, Teaching, and Public Administration. 📚"

    # IT / CS
    if any(w in msg_lower for w in ['it','software','programmer','developer','data science','ai','machine learning','coding']):
        return "IT/Software is one of the hottest career fields. Start with BCA or B.Tech CS, then specialise in full-stack development, data science, AI/ML, cloud computing, or cybersecurity. Companies like TCS, Infosys, Wipro, and global giants like Google and Microsoft hire aggressively. Python, JavaScript, and SQL are must-learn skills! 💻"

    # Salary
    if any(w in msg_lower for w in ['salary','pay','earn','income','package']):
        return "Salaries vary by field. Software Engineering: ₹4–25 LPA (fresher–senior). MBBS doctors: ₹6–20 LPA. MBA (IIM): ₹15–50 LPA. Civil Services: ₹8–12 LPA + perks. Data Science: ₹6–30 LPA. CA: ₹7–25 LPA. Always choose a career based on interest first — you'll naturally excel and earn well. 📈"

    # Exam
    if any(w in msg_lower for w in ['exam','entrance','jee','neet','cat','upsc','gate','clat']):
        return "Key entrance exams in India: JEE (Engineering), NEET (Medical), CAT/MAT (MBA), UPSC/MPSC (Civil Services), GATE (M.Tech), CLAT (Law), NDA (Defence). Start preparing early, use NCERT books as base, and practice previous year papers. Mock tests are essential! 📝"

    # College
    if any(w in msg_lower for w in ['college','university','iit','nit','aiims']):
        return "India's top colleges: IITs & NITs (Engineering), AIIMS/JIPMER (Medical), IIMs (Management), NLUs (Law), Delhi University/JNU (Arts). For BCA, look at Christ University, Manipal, and your state government colleges for good value. Ranking matters, but learning quality and placement records matter more! 🏫"

    # Scholarship
    if 'scholarship' in msg_lower:
        return "There are many scholarships available! National Means-cum-Merit Scholarship, Post-Matric scholarships for SC/ST, Central Sector Scheme, and various private scholarships. Most require income criteria and academic merit. Apply early — deadlines are usually between May-August! 📚"

    # Confusion / unsure
    if any(w in msg_lower for w in ['confused','unsure','dont know','not sure','help me choose','guide me']):
        return "It's completely normal to feel confused — that's why Student Path Finder exists! 😊 Let's approach this step by step: First, what subjects do you enjoy most? Second, what activities energise you? Third, do you prefer working with people, technology, or ideas? Your answers will help narrow down the right career path for you."

    # Help
    if 'help' in msg_lower:
        return "I can help you with:\n🎯 Career options after 10th/12th/degree\n📚 College information\n💰 Scholarships\n📝 Entrance exams\n💼 Job opportunities\n💻 IT/Coding careers\n🏥 Medical careers\nJust ask me anything!"

    # Default
    return "That's a great question about your career journey! 🎓 I'm here to help you navigate options after 10th, 12th, or graduation. Could you tell me your current education level and the subjects/fields you're interested in? That will help me give you the most relevant guidance."

# ─── SEARCH API ────────────────────────────────────────────────────────────

@app.route('/api/search')
def global_search():
    q = request.args.get('q', '').strip()
    if not q or len(q) < 2:
        return jsonify({'careers': [], 'colleges': [], 'scholarships': [], 'posts': []})

    db = get_db()

    careers = db.execute("SELECT * FROM careers WHERE career_option LIKE ? OR description LIKE ? LIMIT 5",
                         (f'%{q}%', f'%{q}%')).fetchall()

    colleges = db.execute("SELECT * FROM colleges WHERE name LIKE ? OR location LIKE ? OR state LIKE ? LIMIT 5",
                         (f'%{q}%', f'%{q}%', f'%{q}%')).fetchall()

    scholarships = db.execute("SELECT * FROM scholarships WHERE name LIKE ? OR provider LIKE ? LIMIT 5",
                             (f'%{q}%', f'%{q}%')).fetchall()

    posts = db.execute("SELECT p.*, u.name as author FROM posts p JOIN users u ON p.user_id=u.id WHERE p.question LIKE ? OR p.tags LIKE ? LIMIT 5",
                       (f'%{q}%', f'%{q}%')).fetchall()

    db.close()

    return jsonify({
        'careers': [dict(c) for c in careers],
        'colleges': [dict(c) for c in colleges],
        'scholarships': [dict(s) for s in scholarships],
        'posts': [dict(p) for p in posts]
    })

# ─── JOBS API ─────────────────────────────────────────────────────────────

@app.route('/api/jobs')
def get_jobs():
    job_type = request.args.get('type')
    category = request.args.get('category')
    search = request.args.get('search')
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 12))

    db = get_db()
    query = 'SELECT * FROM jobs WHERE 1=1'
    params = []

    if job_type:
        query += ' AND job_type=?'
        params.append(job_type)
    if category:
        query += ' AND category=?'
        params.append(category)
    if search:
        query += ' AND (title LIKE ? OR company LIKE ? OR description LIKE ?)'
        params.extend([f'%{search}%', f'%{search}%', f'%{search}%'])

    query += ' ORDER BY created_at DESC'

    total = db.execute(query.replace('SELECT *', 'SELECT COUNT(*)'), params).fetchone()[0]
    offset = (page - 1) * per_page
    jobs = db.execute(query + f' LIMIT {per_page} OFFSET {offset}', params).fetchall()
    db.close()

    return jsonify({
        'jobs': [dict(j) for j in jobs],
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })

@app.route('/api/jobs/<int:jid>')
def get_job(jid):
    db = get_db()
    job = db.execute('SELECT * FROM jobs WHERE id=?', (jid,)).fetchone()
    if job:
        db.execute('UPDATE jobs SET views=views+1 WHERE id=?', (jid,))
        db.commit()
    db.close()
    if job:
        return jsonify(dict(job))
    return jsonify({'error': 'Job not found'}), 404

# ─── NOTIFICATIONS API ────────────────────────────────────────────────────

@app.route('/api/notifications')
@login_required
def get_notifications():
    db = get_db()
    notifications = db.execute('SELECT * FROM notifications WHERE user_id=? ORDER BY created_at DESC LIMIT 20',
                              (session['user_id'],)).fetchall()
    db.close()
    return jsonify([dict(n) for n in notifications])

@app.route('/api/notifications/read/<int:nid>', methods=['POST'])
@login_required
def mark_notification_read(nid):
    db = get_db()
    db.execute('UPDATE notifications SET is_read=1 WHERE id=? AND user_id=?', (nid, session['user_id']))
    db.commit()
    db.close()
    return jsonify({'success': True})

@app.route('/api/notifications/unread-count')
@login_required
def unread_notifications():
    db = get_db()
    count = db.execute('SELECT COUNT(*) FROM notifications WHERE user_id=? AND is_read=0',
                       (session['user_id'],)).fetchone()[0]
    db.close()
    return jsonify({'count': count})

# ─── ADMIN API ───────────────────────────────────────────────────────────

@app.route('/api/admin/stats')
@login_required
@admin_required
def admin_stats():
    db = get_db()
    stats = {
        'users': db.execute('SELECT COUNT(*) FROM users WHERE role="user"').fetchone()[0],
        'careers': db.execute('SELECT COUNT(*) FROM careers').fetchone()[0],
        'colleges': db.execute('SELECT COUNT(*) FROM colleges').fetchone()[0],
        'scholarships': db.execute('SELECT COUNT(*) FROM scholarships').fetchone()[0],
        'posts': db.execute('SELECT COUNT(*) FROM posts').fetchone()[0],
        'comments': db.execute('SELECT COUNT(*) FROM comments').fetchone()[0],
        'chats': db.execute('SELECT COUNT(*) FROM chat').fetchone()[0],
        'jobs': db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0],
        'recent_users': [dict(r) for r in db.execute(
            'SELECT name,email,created_at FROM users WHERE role="user" ORDER BY created_at DESC LIMIT 5').fetchall()],
        'recent_posts': [dict(r) for r in db.execute(
            '''SELECT p.question, u.name as author, p.created_at
               FROM posts p JOIN users u ON p.user_id=u.id
               ORDER BY p.created_at DESC LIMIT 5''').fetchall()],
        'daily_activity': [dict(r) for r in db.execute(
            '''SELECT DATE(created_at) as date, COUNT(*) as count
               FROM user_activity
               WHERE created_at > DATE('now', '-7 days')
               GROUP BY DATE(created_at)''').fetchall()]
    }
    db.close()
    return jsonify(stats)

@app.route('/api/admin/users')
@login_required
@admin_required
def admin_users():
    db = get_db()
    users = db.execute('''SELECT u.*,
                         (SELECT COUNT(*) FROM posts WHERE user_id=u.id) as post_count,
                         (SELECT COUNT(*) FROM comments WHERE user_id=u.id) as comment_count
                         FROM users u ORDER BY u.created_at DESC''').fetchall()
    db.close()
    return jsonify([dict(u) for u in users])

@app.route('/api/admin/users/<int:uid>', methods=['DELETE'])
@login_required
@admin_required
def delete_user(uid):
    db = get_db()
    user = db.execute('SELECT role FROM users WHERE id=?', (uid,)).fetchone()
    if user and user['role'] == 'admin':
        return jsonify({'error': 'Cannot delete admin'}), 400

    db.execute('DELETE FROM bookmarks WHERE user_id=?', (uid,))
    db.execute('DELETE FROM comments WHERE user_id=?', (uid,))
    db.execute('DELETE FROM posts WHERE user_id=?', (uid,))
    db.execute('DELETE FROM chat WHERE user_id=?', (uid,))
    db.execute('DELETE FROM notifications WHERE user_id=?', (uid,))
    db.execute('DELETE FROM users WHERE id=?', (uid,))
    db.commit()
    db.close()
    return jsonify({'success': True})

# ─── SESSION API ─────────────────────────────────────────────────────────

@app.route('/api/session')
def get_session():
    if 'user_id' in session:
        return jsonify({'logged_in': True, 'name': session['user_name'], 'role': session['role'], 'user_id': session['user_id']})
    return jsonify({'logged_in': False})

# Error handlers
@app.errorhandler(404)
def not_found(e):
    if request.is_json:
        return jsonify({'error': 'Not found'}), 404
    return render_template('error.html', error='Page not found'), 404

@app.errorhandler(500)
def server_error(e):
    if request.is_json:
        return jsonify({'error': 'Internal server error'}), 500
    return render_template('error.html', error='Server error'), 500

if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)