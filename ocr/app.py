"""
AI-Powered Answer Sheet Grader
Teachers create exams with questions/answers, students submit answer sheets for grading
"""
from flask import Flask, request, render_template, jsonify, session
from paddleocr import PaddleOCR
import os
import json
import re
import uuid
from datetime import datetime
from werkzeug.utils import secure_filename
import google.generativeai as genai
from PIL import Image
import numpy as np

# Disable OneDNN to avoid Windows memory issues
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU mode

app = Flask(__name__)
app.secret_key = 'gradeai-secret-key-2026'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['EXAMS_FOLDER'] = 'exams'
app.config['SUBMISSIONS_FOLDER'] = 'submissions'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create required folders
for folder in [app.config['UPLOAD_FOLDER'], app.config['EXAMS_FOLDER'], app.config['SUBMISSIONS_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# Initialize PaddleOCR
ocr = PaddleOCR(lang='en')

# Configure Gemini API
GEMINI_API_KEY = "AIzaSyBzwjKusxAqaNp5F_bik7kq_NmcsPumPpQ"
genai.configure(api_key=GEMINI_API_KEY)

# Try multiple model names
GEMINI_MODELS = ['gemini-2.5-flash', 'gemini-1.5-flash-latest', 'gemini-pro']

model = None
for model_name in GEMINI_MODELS:
    try:
        model = genai.GenerativeModel(model_name)
        print(f"Using Gemini model: {model_name}")
        break
    except Exception as e:
        print(f"Model {model_name} not available: {e}")
        continue

if model is None:
    model = genai.GenerativeModel('gemini-pro')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_exams():
    """Get all created exams"""
    exams = []
    exams_folder = app.config['EXAMS_FOLDER']
    for filename in os.listdir(exams_folder):
        if filename.endswith('.json'):
            with open(os.path.join(exams_folder, filename), 'r') as f:
                exam = json.load(f)
                exams.append(exam)
    return sorted(exams, key=lambda x: x.get('created_at', ''), reverse=True)

def get_exam(exam_id):
    """Get a specific exam by ID"""
    filepath = os.path.join(app.config['EXAMS_FOLDER'], f"{exam_id}.json")
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None

def save_exam(exam):
    """Save an exam to file"""
    filepath = os.path.join(app.config['EXAMS_FOLDER'], f"{exam['id']}.json")
    with open(filepath, 'w') as f:
        json.dump(exam, f, indent=2)

def save_submission(submission):
    """Save a student submission"""
    filepath = os.path.join(app.config['SUBMISSIONS_FOLDER'], f"{submission['id']}.json")
    with open(filepath, 'w') as f:
        json.dump(submission, f, indent=2)

def get_submissions(exam_id=None):
    """Get all submissions, optionally filtered by exam"""
    submissions = []
    folder = app.config['SUBMISSIONS_FOLDER']
    for filename in os.listdir(folder):
        if filename.endswith('.json'):
            with open(os.path.join(folder, filename), 'r') as f:
                sub = json.load(f)
                if exam_id is None or sub.get('exam_id') == exam_id:
                    submissions.append(sub)
    return sorted(submissions, key=lambda x: x.get('submitted_at', ''), reverse=True)

def preprocess_image(filepath):
    """Preprocess image to avoid PaddleOCR memory issues"""
    try:
        img = Image.open(filepath)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        max_size = 2000
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        
        if min(img.size) < 50:
            ratio = 50 / min(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        
        preprocessed_path = filepath.rsplit('.', 1)[0] + '_preprocessed.png'
        img.save(preprocessed_path, 'PNG')
        return preprocessed_path
    except Exception as e:
        print(f"Image preprocessing error: {e}")
        return filepath

def extract_text_from_image(filepath):
    """Extract text from image using PaddleOCR"""
    processed_path = preprocess_image(filepath)
    extracted_lines = []
    
    try:
        result = ocr.ocr(processed_path)
        
        if result and len(result) > 0:
            ocr_result = result[0]
            
            if hasattr(ocr_result, 'get') or isinstance(ocr_result, dict):
                rec_texts = ocr_result.get('rec_texts', [])
                for text in rec_texts:
                    if text.strip():
                        extracted_lines.append(text.strip())
            elif isinstance(ocr_result, list):
                for line in ocr_result:
                    try:
                        if line and len(line) > 1 and line[1]:
                            text = line[1][0]
                            if text.strip():
                                extracted_lines.append(text.strip())
                    except (IndexError, TypeError):
                        continue
    except Exception as e:
        print(f"OCR error: {e}")
    finally:
        if processed_path != filepath and os.path.exists(processed_path):
            try:
                os.remove(processed_path)
            except:
                pass
    
    return '\n'.join(extracted_lines)

def grade_with_gemini(extracted_text, exam):
    """Grade the student's answers against the exam's answer key"""
    import time
    
    # Build the answer key from exam questions
    answer_key = "\n".join([
        f"Q{i+1}: {q['question']}\nCorrect Answer: {q['answer']}\nMarks: {q.get('marks', 10)}"
        for i, q in enumerate(exam.get('questions', []))
    ])
    
    prompt = f"""You are an expert academic grader. Grade the student's answers based on the provided answer key.

EXAM: {exam.get('title', 'Untitled Exam')}
SUBJECT: {exam.get('subject', 'General')}

ANSWER KEY (PROVIDED BY TEACHER):
{answer_key}

STUDENT'S ANSWER SHEET (EXTRACTED VIA OCR):
{extracted_text}

YOUR TASK:
1. Match each student answer to the corresponding question from the answer key
2. Compare the student's answer with the correct answer
3. Award marks based on correctness (partial marks allowed for partially correct answers)
4. Provide brief feedback for each answer

RESPOND IN THIS EXACT JSON FORMAT:
{{
    "student_name": "extracted name if found or 'Unknown Student'",
    "questions": [
        {{
            "question_number": 1,
            "question_text": "the question",
            "correct_answer": "from answer key",
            "student_answer": "what the student wrote (or 'Not Answered' if missing)",
            "is_correct": true/false,
            "score": 8,
            "max_score": 10,
            "feedback": "Brief explanation"
        }}
    ],
    "total_score": 0,
    "max_total_score": 0,
    "percentage": 0,
    "grade": "A/B/C/D/F based on percentage",
    "overall_feedback": "General comments about student's performance",
    "suggestions": ["Areas for improvement"]
}}

Be lenient with OCR errors and spelling mistakes. Focus on whether the core concept/answer is correct.
Respond ONLY with valid JSON."""

    max_retries = 3
    retry_delay = 60
    
    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            if response_text.startswith('```'):
                response_text = re.sub(r'^```json?\n?', '', response_text)
                response_text = re.sub(r'\n?```$', '', response_text)
            
            grading_result = json.loads(response_text)
            return grading_result
            
        except json.JSONDecodeError as e:
            return {
                "error": "Failed to parse AI response",
                "raw_response": response_text if 'response_text' in locals() else str(e)
            }
        except Exception as e:
            error_str = str(e).lower()
            if '429' in str(e) or 'quota' in error_str or 'rate' in error_str:
                if attempt < max_retries - 1:
                    print(f"Rate limit hit, waiting {retry_delay}s...")
                    time.sleep(retry_delay)
                    retry_delay *= 2
                    continue
            return {"error": str(e)}
    
    return {"error": "Max retries exceeded. Please try again later."}

# ==================== ROUTES ====================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/exams', methods=['GET'])
def list_exams():
    """Get all exams"""
    exams = get_exams()
    # Return only safe info for students
    safe_exams = [{
        'id': e['id'],
        'title': e['title'],
        'subject': e['subject'],
        'total_questions': len(e.get('questions', [])),
        'total_marks': sum(q.get('marks', 10) for q in e.get('questions', [])),
        'created_at': e.get('created_at'),
        'created_by': e.get('created_by', 'Teacher')
    } for e in exams]
    return jsonify(safe_exams)

@app.route('/api/exams', methods=['POST'])
def create_exam():
    """Create a new exam (teacher)"""
    data = request.json
    
    if not data.get('title'):
        return jsonify({'error': 'Exam title is required'}), 400
    
    if not data.get('questions') or len(data['questions']) == 0:
        return jsonify({'error': 'At least one question is required'}), 400
    
    exam = {
        'id': str(uuid.uuid4())[:8],
        'title': data['title'],
        'subject': data.get('subject', 'General'),
        'description': data.get('description', ''),
        'created_by': data.get('created_by', 'Teacher'),
        'created_at': datetime.now().isoformat(),
        'questions': data['questions']  # [{question, answer, marks}, ...]
    }
    
    save_exam(exam)
    return jsonify({'success': True, 'exam': exam})

@app.route('/api/exams/<exam_id>', methods=['GET'])
def get_exam_details(exam_id):
    """Get exam details (without answers for students)"""
    exam = get_exam(exam_id)
    if not exam:
        return jsonify({'error': 'Exam not found'}), 404
    
    # Return without answers for students
    safe_exam = {
        'id': exam['id'],
        'title': exam['title'],
        'subject': exam['subject'],
        'description': exam.get('description', ''),
        'questions': [{'number': i+1, 'question': q['question'], 'marks': q.get('marks', 10)} 
                     for i, q in enumerate(exam.get('questions', []))],
        'total_marks': sum(q.get('marks', 10) for q in exam.get('questions', []))
    }
    return jsonify(safe_exam)

@app.route('/api/exams/<exam_id>/full', methods=['GET'])
def get_exam_full(exam_id):
    """Get full exam details including answers (teacher only)"""
    exam = get_exam(exam_id)
    if not exam:
        return jsonify({'error': 'Exam not found'}), 404
    return jsonify(exam)

@app.route('/api/exams/<exam_id>', methods=['DELETE'])
def delete_exam(exam_id):
    """Delete an exam"""
    filepath = os.path.join(app.config['EXAMS_FOLDER'], f"{exam_id}.json")
    if os.path.exists(filepath):
        os.remove(filepath)
        return jsonify({'success': True})
    return jsonify({'error': 'Exam not found'}), 404

@app.route('/api/submit', methods=['POST'])
def submit_answer_sheet():
    """Student submits their answer sheet for grading"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    exam_id = request.form.get('exam_id')
    student_name = request.form.get('student_name', 'Unknown Student')
    
    if not exam_id:
        return jsonify({'error': 'Please select an exam'}), 400
    
    exam = get_exam(exam_id)
    if not exam:
        return jsonify({'error': 'Exam not found'}), 404
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{uuid.uuid4()}_{filename}")
        file.save(filepath)
        
        try:
            # Extract text using OCR
            extracted_text = extract_text_from_image(filepath)
            
            if not extracted_text.strip():
                os.remove(filepath)
                return jsonify({
                    'error': 'No text could be extracted. Please ensure the image is clear.'
                }), 400
            
            # Grade using Gemini
            grading_result = grade_with_gemini(extracted_text, exam)
            
            # Save submission
            submission = {
                'id': str(uuid.uuid4())[:8],
                'exam_id': exam_id,
                'exam_title': exam['title'],
                'student_name': student_name,
                'submitted_at': datetime.now().isoformat(),
                'extracted_text': extracted_text,
                'grading': grading_result
            }
            save_submission(submission)
            
            # Clean up
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'submission_id': submission['id'],
                'extracted_text': extracted_text,
                'grading': grading_result
            })
            
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/api/submissions', methods=['GET'])
def list_submissions():
    """Get all submissions (teacher view)"""
    exam_id = request.args.get('exam_id')
    submissions = get_submissions(exam_id)
    return jsonify(submissions)

@app.route('/api/submissions/<submission_id>', methods=['GET'])
def get_submission(submission_id):
    """Get a specific submission"""
    filepath = os.path.join(app.config['SUBMISSIONS_FOLDER'], f"{submission_id}.json")
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return jsonify(json.load(f))
    return jsonify({'error': 'Submission not found'}), 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
