from flask import Flask, render_template, Response, jsonify, request
import base64
import numpy as np
import cv2
import face_recognition
from camera import VisionCamera
from database import get_recent_logs, save_face, get_all_faces, delete_face

app = Flask(__name__)
camera = None

def get_camera():
    global camera
    if camera is None:
        camera = VisionCamera()
    return camera

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register')
def register_page():
    global camera
    if camera is not None:
        if hasattr(camera, 'video'):
            camera.video.release()
        camera = None
    return render_template('register.html')

def gen_frames(camera):
    while True:
        frame = camera.get_frame()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
        else:
            break

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(get_camera()),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    cam = get_camera()
    logs = get_recent_logs(20)
    
    # Format logs for Chart.js
    labels = [log['timestamp'].strftime("%H:%M:%S") for log in logs]
    head_counts = [log['head_count'] for log in logs]
    
    recognized_names = [name for name in cam.current_faces if name != 'Unknown']
    
    return jsonify({
        'current_head_count': cam.current_head_count,
        'current_faces': recognized_names,
        'chart_labels': labels,
        'chart_data': head_counts
    })

@app.route('/api/register-face', methods=['POST'])
def register_face():
    data = request.json
    name = data.get('name')
    image_b64 = data.get('image')

    if not name or not image_b64:
        return jsonify({"error": "Name and image are required"}), 400

    try:
        header, encoded = image_b64.split(',', 1)
        image_data = base64.b64decode(encoded)
        
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        encodings = face_recognition.face_encodings(rgb_img)
        
        if not encodings:
            return jsonify({"error": "No face detected in the image"}), 400
            
        if len(encodings) > 1:
            return jsonify({"error": "Multiple faces detected. Please make sure only one face is visible."}), 400
            
        encoding = encodings[0]
        save_face(name, encoding, image_b64)
        
        if camera is not None:
            camera.reload_encodings()
            
        return jsonify({"success": True, "message": f"Face registered successfully for {name}"})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/faces', methods=['GET'])
def list_faces():
    faces = get_all_faces()
    return jsonify({"faces": [{"name": f["name"]} for f in faces]})

@app.route('/api/faces/<name>', methods=['DELETE'])
def delete_face_endpoint(name):
    delete_face(name)
    if camera is not None:
        camera.reload_encodings()
    return jsonify({"success": True, "message": f"Deleted {name}"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
