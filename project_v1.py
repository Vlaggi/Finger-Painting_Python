import cv2
import cvui
import os
import mediapipe as mp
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
                                       min_hand_detection_confidence=0.7,
                                       min_hand_presence_confidence=0.7,
                                       min_tracking_confidence=0.7)

landmarker=vision.HandLandmarker.create_from_options(options)


def count_finger(landmarks):
    #function that counts fingers
    fingers=[] #empty list of fingers/It will take True or False values
    if landmarks[4].x < landmarks[3].x: #For the thumb, we take the x-axis due to its joint 
            fingers.append(True)
    else:
         fingers.append(False)
    for tip in [8,12,16,20]:
        fingers.append(landmarks[tip].y < landmarks[tip-2].y) #checks if my 4 finger are open or not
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
cap=cv2.VideoCapture(0)
isMenuClosed = True #Variable to check whether the Menu is enabled or not

#-------------------
#Variable Initialization out of the While Loop
#-------------------
btn_x = int(SCREEN_W * 0.95) #Button coordinates 
btn1_y = int(SCREEN_H * 0.01)
btn2_y = int(SCREEN_H * 0.95)
winTopLeftX = int(SCREEN_W * 0.8) #Coordinate of the top left corner of the window, parameter for .window method
win_w = int(SCREEN_W * 0.20) #window size
win_h = int(SCREEN_H)

while True:
    ret,frame=cap.read()
    if not ret:
         break
    
    frame = cv2.resize(frame, (SCREEN_W, SCREEN_H)) #resizing the frame according to monitor resolution and not capture res
    frame=cv2.flip(frame,1) #flips the camera left to right
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) #numpy array
    mp_Image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) 

    if isMenuClosed:
        if cvui.button(frame, btn_x, btn1_y, 'Open Menu'): #Button Creation 
             isMenuClosed = False #When the button is clicked the variable changes from false to true so the menu opens on line

    else:
         cvui.window(frame, winTopLeftX, 0, win_w, win_h, 'Options Menu') #Menu window creation
         if cvui.button(frame, btn_x, btn2_y, 'Close Menu'):
              isMenuClosed = True

    result=landmarker.detect(mp_Image)
    if result.hand_landmarks: #if the AI sucessfully detected at least one hand, it runs this if statement
        for hand_landmarks in result.hand_landmarks:
            finger_count=count_finger(hand_landmarks) #the number of fingers

            h,w,c= frame.shape # height,width and color channel 
            
            index_tip= hand_landmarks[8]
            middle_tip= hand_landmarks[12]
            cx= int(index_tip.x * w) #Coordinates of index landmarks in x-axis
            cy=int(index_tip.y * h) #Coordinates of index landmarks in y-axis
            mx=int(middle_tip.x * w) #Coordinate of middle landmarks in x-axis
            my=int(middle_tip.y *h) #Coordinate of middle landmarks in y-axis
            cv2.circle(frame,(mx,my),8,(124,200,5),-1) #Draw circles in the handlandmarks with coordinates (mx,my)
            cv2.circle(frame,(cx,cy),8,(124,200,5),-1)#Draw circles in the handlandmarks with coordinates (cx,cy)
        cv2.putText(frame,f'Fingers:{finger_count}',(10,30),cv2.FONT_HERSHEY_DUPLEX,1,(23,35,255),2)


    cvui.update()
    cv2.imshow(windowName,frame)
    if cv2.waitKey(1)==ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()
