import cv2
import os
import mediapipe as mp
import numpy as np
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
                                       min_hand_detection_confidence=0.5,
                                       min_hand_presence_confidence=0.5,   
                                       min_tracking_confidence=0.5)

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
        fingers.append(landmarks[tip].y < landmarks[tip-2].y) #checks if my 4 finger are open or not
    return fingers.count(True) #we are interested in the True values (which means how many fingers are up)

#--------------------
#Video Capture 
#--------------------

cap=cv2.VideoCapture(0)
canvas= None 
previous_x , previous_y = None, None

while True:
    ret,frame=cap.read()
    frame=cv2.flip(frame,1) #flips the camera left to right
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) #numpy array (takes the frame and converts it to rgb instead of bgr)
    if canvas is None:
        canvas=frame.copy()*0
    mp_Image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) 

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
        cv2.circle(rgb,(cx,cy),8,(5,200,124),-1)#Draw circles in the handlandmarks with coordinates (cx,cy)
        cv2.circle(rgb,(mx,my),8,(5,200,124),-1)#Draw circlese in the handlandmarks with coordinates (mx,my)

        
        warning_msg=check_hand(hand_landmarks,hand_label)

        if warning_msg:
             cv2.putText(rgb,warning_msg,(10,30),cv2.FONT_HERSHEY_DUPLEX,1,(255,35,23),2)
        else:
             cv2.putText(rgb,f'Fingers:{finger_count}',(10,30),cv2.FONT_HERSHEY_DUPLEX,1,(255,35,23),2)
        
        if finger_count==1 and hand_landmarks[8].y < hand_landmarks[6].y:
            if previous_x is None:
                previous_x,previous_y =cx,cy
            
            cv2.line(canvas,(previous_x,previous_y),(cx,cy),(255,255,0),thickness=17,lineType=cv2.LINE_AA)
            previous_x,previous_y=cx,cy
        else:
            previous_x,previous_y=None,None
    
    rgb=cv2.add(rgb,canvas)
    bgr_frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR) #convert it back to bgr cuz cv2 excepts images in bgr format not rgb

    cv2.imshow('my_eikona',bgr_frame)
    if cv2.waitKey(1)==ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()
