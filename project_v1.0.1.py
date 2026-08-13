import cv2
import cvui
import os
import mediapipe as mp
import numpy as np #import of numpy to create blank frame for the case where there is no return from capture.
import tkinter as tk #import of tkinter for instant communication with system and retrieval of monitor resolution info
from mediapipe.tasks import python
from mediapipe.tasks.python import vision 


script_dir = os.path.dirname(os.path.abspath(__file__))
model_absolute_path = os.path.join(script_dir, 'hand_landmarker.task')
#--------------------------------------
#Configure the tasks API with Live Stream Settings
#-------------------------------------- 
base_options=python.BaseOptions(model_asset_path=model_absolute_path)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=1,
                                       running_mode=vision.RunningMode.IMAGE,
                                       #result_callback=track_callback, 
                                       min_hand_detection_confidence=0.8,
                                       min_hand_presence_confidence=0.8,   
                                       min_tracking_confidence=0.7)

landmarker=vision.HandLandmarker.create_from_options(options)

def check_hand(landmarks,hand_label):
     if hand_label=='Left':
          if hand_landmarks[2].x > hand_landmarks[17].x:
               return 'Wrong Direction'
     elif hand_label=='Right':
          if hand_landmarks[2].x < hand_landmarks[17].x:
               return 'Wrong Direction'
     return ''

def count_finger(landmarks,hand_label): #boolean 
    #function that counts fingers
    fingers=[] #empty list of fingers/It will take True or False values
    if hand_label=='Left':
        if landmarks[4].x <landmarks[3].x: #For the thumb, we take the x-axis due to its joint 
            fingers.append(True)
        else:
         fingers.append(False)
    elif hand_label=='Right':
        if landmarks[4].x>landmarks[3].x:
            fingers.append(True)
        else:
            fingers.append(False)

    for tip in [8,12,16,20]:
        fingers.append(landmarks[tip].y < landmarks[tip-3].y) #checks if my 4 finger are open or not
    return fingers.count(True) #we are interested in the True values (which means how many fingers are up)

#--------------------
#TKinter to retrieve screen resolution info
#--------------------
root = tk.Tk()
SCREEN_W = root.winfo_screenwidth()
SCREEN_H = root.winfo_screenheight()
root.destroy() #closing the invisible tkinter window

#--------------------
#CV2 Window Properties
#--------------------
windowName = 'Test'
cv2.namedWindow(windowName, cv2.WINDOW_NORMAL) #Creates a normal resizable window
cv2.setWindowProperty(windowName, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN) #Forces fullscreen on window (landmark, button and window coordinates are still relative to video capturing resolution, not monitor resolution)

#--------------------
#Video Capture 
#--------------------
cvui.init(windowName)
cap=cv2.VideoCapture(0, cv2.CAP_DSHOW) #second parameter added for acceleration of camera launch
canvas= None 
previous_x , previous_y = None, None

#-------------------
#Variable Initialization out of the While Loop
#-------------------
btn_x = SCREEN_W - 130 #Button coordinates 
btn1_y = int(SCREEN_H * 0.11) - 30
btn2_y = SCREEN_H - 50
winTopLeftX = int(SCREEN_W * 0.8) #Coordinate of the top left corner of the window, parameter for .window method
win_w = int(SCREEN_W) #window size
win_h = int(SCREEN_H * 0.15)
isMenuClosed = True #Variable to check whether the Menu is enabled or not
isScanning = False #Variable to check whether the scanning rectangle will be on or not
scannedColors = [] #List where the colors are saved
selectedC = -1 #Variable initialization for the currently selected color. If no scan has been perfromed it will stay as -1, else it will change to the color that has been picked.
frame2 = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8) #creation of blank frame in the case where the is no ret.

while True:
    ret,frame=cap.read()
    
    if not ret:
        frame2[:]=(128,128,128)
        cvui.text(frame2, int(SCREEN_W/3 + 20), int(SCREEN_H/2), 'No camera feed detected. Please make sure your camera is connected properly.', 0.6, 0xff0000)
        if cvui.button(frame2, int(SCREEN_W/2 - 50), int(SCREEN_H/2 + 50), 'Refresh'):
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) #re-initialization of the camera capture after button press in the case the camera feed is restored
            
        cvui.update()
        cv2.imshow(windowName, frame2)
        if cv2.waitKey(1) == ord('q'):
            break 
        continue #return to the top of the while loop

    frame=cv2.resize(frame, (SCREEN_W, SCREEN_H)) #resizing the frame according to monitor resolution and not capture res
    frame=cv2.flip(frame,1) #flips the camera left to right
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) #numpy array
    if canvas is None:
        canvas=frame.copy()*0
    mp_Image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) 

    if isMenuClosed:
        if cvui.button(rgb, btn_x, btn1_y, 'Open Menu'): #Button Creation 
             isMenuClosed = False #When the button is clicked the variable changes from false to true so the menu opens on line

    else:
         cvui.window(rgb, 0, 0, win_w, win_h, 'Options Menu') #Menu window creation
         if not isScanning:
            if cvui.button(rgb, btn_x - 250, btn1_y, 'Toggle Scanning: Off'):
                 isScanning = True
                 isMenuClosed = True

         else:
             if cvui.button(rgb, btn_x - 250, btn1_y, 'Toggle Scanning: On'):
                 isScanning = False
                 isMenuClosed = True

             if cvui.button(rgb, btn_x - 250, btn1_y - 35, 'Scan'): #usage of kmeans algorithm to extract visible colors within the scanning rectangle using three color channels (rgb)
                scanFrame = rgb[int(SCREEN_H * 0.5) : int(SCREEN_H * 0.9), int(SCREEN_W * 0.78) : int(SCREEN_W * 0.92)]
                pixelData = scanFrame.reshape((-1,3))
                pixelData = np.float32(pixelData)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 10, 1.0)
                K = 6
                _, _, centers = cv2.kmeans(pixelData, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
                colors = []
                scannedColors.clear()
                for i,c in enumerate(centers):
                    colors.append(np.uint8(c))
                    colorTuple = (int(c[0]), int(c[1]), int(c[2]))
                    scannedColors.append(colorTuple)
                isScanning = False

         for i, color_tuple in enumerate(scannedColors): #creation of the color palette using rectangles and interactive areas that are responsive to clicks
            if i%2 == 0:
                cv2.rectangle(rgb, (int(SCREEN_W * 0.1 + i*120), int(SCREEN_H*0.05 - 20)), (int(SCREEN_W*0.12 + i*120), int(SCREEN_H*0.08 - 20)), color_tuple, -1)
                if cvui.iarea(int(SCREEN_W * 0.1 + i*120), int(SCREEN_H*0.05 - 20), int((SCREEN_W*0.12 + i*120) - (SCREEN_W * 0.1 + i*120)), int((SCREEN_H*0.08 - 20) - (SCREEN_H*0.05 - 20))) == cvui.CLICK:
                    selectedC = i
            else:
                cv2.rectangle(rgb, (int(SCREEN_W * 0.1 + (i-1)*120), int(SCREEN_H*0.05 + 55)), (int(SCREEN_W*0.12 + (i-1)*120), int(SCREEN_H*0.08 + 55)), color_tuple, -1)
                if cvui.iarea(int(SCREEN_W * 0.1 + (i-1)*120), int(SCREEN_H*0.05 + 55), int((SCREEN_W*0.12 + (i-1)*120) - (SCREEN_W * 0.1 + (i-1)*120)), int((SCREEN_H*0.08 + 55) - (SCREEN_H*0.05 + 55))) == cvui.CLICK:
                    selectedC = i

         if cvui.button(rgb, btn_x, btn1_y, 'Close Menu'):
              isMenuClosed = True

         if cvui.button(rgb, btn_x + 40, btn1_y - 35, 'Exit'):
              break
         
         if cvui.button(rgb, btn_x - 90, btn1_y - 35, 'Reset'):
              canvas=frame.copy()*0
    
    if isScanning: #creation of the rectangle of the scanning area
       cv2.rectangle(rgb, (int(SCREEN_W * 0.78), int(SCREEN_H * 0.5)),(int(SCREEN_W * 0.92), int(SCREEN_H * 0.9)), (0,255,0), 5)

    result=landmarker.detect(mp_Image)
    if result.hand_landmarks: #if the AI sucessfully detected at least one hand, it runs this if statement
        for idx,hand_landmarks in enumerate(result.hand_landmarks):
            hand_label=result.handedness[idx][0].category_name
            finger_count=count_finger(hand_landmarks,hand_label) #the number of fingers
            

            h,w,c= rgb.shape # height,width and color channel 
            
            index_tip=hand_landmarks[8]
            middle_tip=hand_landmarks[12]
        cx= int(index_tip.x * w) #Coordinates of landmarks in x-axis
        cy=int(index_tip.y * h) #Coordinates of landmarks in y-axis
        mx= int(middle_tip.x * w)
        my=int(middle_tip.y*h)
        if selectedC != -1 and selectedC < len(scannedColors):
            cv2.circle(rgb,(cx,cy),8,scannedColors[selectedC],-1) #Drawing the circles on the fingertips with the color that's currently selected to be used for painting.
            cv2.circle(rgb,(mx,my),8,scannedColors[selectedC],-1)
        else:
            cv2.circle(rgb,(cx,cy),8,(5,200,124),-1)#Draw circles in the handlandmarks with coordinates (cx,cy)
            cv2.circle(rgb,(mx,my),8,(5,200,124),-1)#Draw circles in the handlandmarks with coordinates (mx,my)
        #cv2.putText(frame,f'Fingers:{finger_count}',(10,30),cv2.FONT_HERSHEY_DUPLEX,1,(23,35,255),2)

        warning_msg=check_hand(hand_landmarks,hand_label)

        if warning_msg:
             cv2.putText(rgb,warning_msg,(10,h-15),cv2.FONT_HERSHEY_DUPLEX,1,(255,35,23),2)
        else:
             cv2.putText(rgb,f'Fingers:{finger_count}',(10,h-15),cv2.FONT_HERSHEY_DUPLEX,1,(255,35,23),2)

        #if finger_count==1 and hand_landmarks[8].y < hand_landmarks[6].y:
        if hand_landmarks[12].y > hand_landmarks[10].y and hand_landmarks[8].y < hand_landmarks[6].y: #improved 'if' case for finger tracking while painting
            if len(scannedColors) > 0:
                if previous_x is None:
                    previous_x,previous_y =cx,cy
                
                if selectedC != -1:
                    paintColor = scannedColors[selectedC]
                    cv2.line(canvas,(previous_x,previous_y),(cx,cy),paintColor,thickness=17,lineType=cv2.LINE_AA)
                
                previous_x,previous_y=cx,cy
            else:
                previous_x,previous_y=None,None
        else:
            previous_x,previous_y=None,None 
    
    rgb=cv2.add(rgb,canvas)

    bgr_frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    
    cvui.update()
    cv2.imshow(windowName,bgr_frame)
    if cv2.waitKey(1)==ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()
