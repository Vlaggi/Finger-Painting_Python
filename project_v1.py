import cv2
import os
import mediapipe as mp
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
#Video Capture 
#--------------------

cap=cv2.VideoCapture(0)

while True:
    ret,frame=cap.read()
    frame=cv2.flip(frame,1) #flips the camera left to right
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) #numpy array
    mp_Image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) 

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



    cv2.imshow('Frame',frame)
    if cv2.waitKey(1)==ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()
