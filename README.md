# 🎾 Tennis Analytics AI

An AI-powered Tennis Analytics System that uses Computer Vision and Deep Learning to analyze tennis match videos and generate meaningful performance insights.

Developed using **YOLOv8**, **OpenCV**, and **Python**, the system tracks players and the tennis ball, generates movement heatmaps, visualizes trajectories, estimates scores, and analyzes player behavior through an interactive desktop application.

---

## 🚀 Features

### 👤 Player Detection & Tracking
- Real-time player detection using YOLOv8
- Multi-object tracking with ByteTrack
- Stable player assignment throughout the match

### 🎾 Ball Detection & Tracking
- Tennis ball localization across video frames
- Ball trajectory visualization
- Ball movement analysis

### 🔥 Movement Heatmaps
- Generate individual heatmaps for each player
- Identify dominant court zones and movement patterns

### 📈 Trajectory Analysis
- Visualize player movement paths
- Compare positioning strategies during rallies

### 📊 Match Analytics
- Average player speed
- Maximum player speed
- Court coverage analysis
- Movement statistics

### 🏆 Play Style Classification

The system automatically classifies players as:

- Aggressive Net-Rusher
- Defensive Baseliner
- All-Court Player
- Balanced Player

### 🎯 Score Estimation
- Automatic point estimation based on ball boundary events
- Match event logging and reporting

### 🖥️ Interactive GUI
- Video file selection
- Analysis configuration options
- Live progress tracking
- Output management

### 📦 Standalone Executable
- Packaged using PyInstaller
- Runs on Windows without requiring Python installation

---

## 🛠️ Tech Stack

| Category | Technologies |
|-----------|-------------|
| AI & Computer Vision | YOLOv8, ByteTrack, OpenCV |
| Data Processing | NumPy, Matplotlib |
| GUI Development | Tkinter |
| Packaging | PyInstaller |
| Language | Python 3.x |

---

## 📂 Project Structure

```text
Tennis-Analytics-AI/
│
├── src/
│   ├── analyzer.py
│   ├── gui.py
│
├── main.py
├── cli_runner.py
├── requirements.txt
├── README.md
├── AIE501_Tennis_Analytics_Report.pdf
│
├── TennisAnalytics.spec
├── TennisPerformanceAI.spec
└── build_exe.bat
```

---

## ⚙️ System Workflow

1. User selects a tennis match video.
2. YOLOv8 detects players and the tennis ball.
3. ByteTrack tracks player movement across frames.
4. The system generates:
   - Heatmaps
   - Player trajectories
   - Ball trajectories
   - Match statistics
   - Performance reports
5. Results are saved automatically in the outputs folder.

---

## 📊 Generated Outputs

The system automatically generates:

- 🔥 Player Heatmaps
- 📈 Player Trajectories
- 🎾 Ball Trajectory Maps
- 📊 Performance Comparison Charts
- 📄 Match Statistics Reports
- 📁 JSON Analysis Files
- 🎥 Processed Annotated Videos

Example Outputs:

```text
heatmap_P1.png
heatmap_P2.png
trajectories.png
ball_trajectory.png
comparison.png
analysis.json
summary.txt
processed_video.avi
```

---

## 🚀 Installation

### Clone the Repository

```bash
git clone https://github.com/walaasoudy/Tennis-Analytics-AI.git
cd Tennis-Analytics-AI
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
python main.py
```

---

## 📦 Build Executable

```bash
pyinstaller --onefile --windowed --name TennisAnalytics main.py
```

Or use:

```bash
build_exe.bat
```

---

## 🎯 Key AI Features

### Object Detection
- YOLOv8 Medium Model (YOLOv8m)
- Person Detection
- Sports Ball Detection

### Multi-Object Tracking
- ByteTrack Integration
- Stable Player Identification

### Performance Analysis
- Court Coverage
- Movement Density
- Speed Estimation
- Tactical Zone Analysis

### Tactical Classification
Players are classified according to court-position behavior:

| Style | Description |
|---------|-------------|
| Aggressive Net-Rusher | Frequently approaches the net |
| Defensive Baseliner | Remains near baseline |
| All-Court Player | Balanced movement across the court |
| Balanced | No dominant positioning strategy |

---

## 📖 Research Report

This project was developed as part of:

**AIE 501 — AI Sports Analytics**  
**Zewail City of Science and Technology**

Supervisor: **Dr. Ahmed Magdy**

The complete technical report is included in:

```text
AIE501_Tennis_Analytics_Report.pdf
```

---

## 🔮 Future Improvements

- Real-time video analysis
- Court line detection
- Homography transformation
- Real-world speed estimation (km/h)
- Rally detection and statistics
- Advanced score tracking
- TrackNet integration for improved ball tracking
- Multi-sport support (Badminton, Squash, Table Tennis)

---

## 👩‍💻 Author

**Walaa Soudy**

AI Engineer | Backend Developer | Computer Vision Enthusiast

GitHub: https://github.com/walaasoudy

LinkedIn: www.linkedin.com/in/walaa-soudy

---

## ⭐ Project Highlights

✅ YOLOv8-Based Detection  
✅ Multi-Object Tracking  
✅ Tennis Ball Tracking  
✅ Heatmap Generation  
✅ Tactical Analysis  
✅ Score Estimation  
✅ Desktop GUI Application  
✅ Executable Deployment  
✅ AI-Powered Sports Analytics
