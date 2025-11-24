""""
Hand Tracking Brush using MediaPipe
Draw with your index finger and change colors with gestures!
Author: ADham Omar
Insta :adhamomar1112
github:https://github.com/Adham106-lab
Date: November 2025
Requirements:
pip install mediapipe opencv-python numpy

Controls:
- Index finger UP (others down) = Draw
- Peace sign (Index + Middle) = Change color
- Open palm (all fingers up) = Erase mode
"""

import mediapipe as mp
import cv2
import numpy as np
from collections import deque

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

class HandBrush:
    def __init__(self):
        # Canvas for drawing
        self.canvas = None

        # Drawing settings
        self.brush_thickness = 15
        self.eraser_thickness = 50

        # Available colors (BGR format)
        self.colors = [
            {'name': 'Blue', 'bgr': (255, 0, 0)},
            {'name': 'Green', 'bgr': (0, 255, 0)},
            {'name': 'Red', 'bgr': (0, 0, 255)},
            {'name': 'Yellow', 'bgr': (0, 255, 255)},
            {'name': 'Purple', 'bgr': (255, 0, 255)},
            {'name': 'Cyan', 'bgr': (255, 255, 0)},
            {'name': 'Orange', 'bgr': (0, 165, 255)},
            {'name': 'Pink', 'bgr': (203, 192, 255)},
            {'name': 'White', 'bgr': (255, 255, 255)},
        ]
        self.current_color_index = 0
        self.current_color = self.colors[0]['bgr']

        # Drawing state for two hands
        self.prev_positions = {}  # Store previous position for each hand
        self.drawing_points = deque(maxlen=512)
        self.erase_mode = False

    def initialize_canvas(self, frame_shape):
        """Initialize or reset canvas"""
        h, w = frame_shape[:2]
        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

    def is_finger_extended(self, landmarks, tip_idx, pip_idx):
        """Check if a finger is extended"""
        return landmarks[tip_idx].y < landmarks[pip_idx].y

    def detect_gesture(self, hand_landmarks):
        """Detect hand gesture for different actions"""
        landmarks = hand_landmarks.landmark

        # Finger indices
        THUMB_TIP = 4
        INDEX_TIP = 8
        MIDDLE_TIP = 12
        RING_TIP = 16
        PINKY_TIP = 20

        INDEX_PIP = 6
        MIDDLE_PIP = 10
        RING_PIP = 14
        PINKY_PIP = 18

        # Check which fingers are extended
        index_up = self.is_finger_extended(landmarks, INDEX_TIP, INDEX_PIP)
        middle_up = self.is_finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        ring_up = self.is_finger_extended(landmarks, RING_TIP, RING_PIP)
        pinky_up = self.is_finger_extended(landmarks, PINKY_TIP, PINKY_PIP)

        # Get index finger position
        index_x = int(landmarks[INDEX_TIP].x * self.canvas.shape[1])
        index_y = int(landmarks[INDEX_TIP].y * self.canvas.shape[0])

        # Gesture detection
        # 1. Drawing mode: Only index finger up
        if index_up and not middle_up and not ring_up and not pinky_up:
            return 'draw', (index_x, index_y)

        # 2. Change color: Peace sign (index + middle up)
        elif index_up and middle_up and not ring_up and not pinky_up:
            return 'color_change', (index_x, index_y)

        # 3. Erase mode: All fingers up
        elif index_up and middle_up and ring_up and pinky_up:
            return 'erase', (index_x, index_y)

        return 'none', None

    def change_color(self):
        """Cycle to next color"""
        self.current_color_index = (self.current_color_index + 1) % len(self.colors)
        self.current_color = self.colors[self.current_color_index]['bgr']

    def draw_color_palette(self, frame):
        """Draw color palette on frame"""
        palette_height = 80
        palette_width = frame.shape[1]

        # Draw background for palette
        cv2.rectangle(frame, (0, 0), (palette_width, palette_height), (50, 50, 50), -1)

        # Draw color swatches
        swatch_width = palette_width // len(self.colors)
        for i, color in enumerate(self.colors):
            x1 = i * swatch_width
            x2 = (i + 1) * swatch_width

            # Highlight current color
            if i == self.current_color_index:
                cv2.rectangle(frame, (x1 + 5, 10), (x2 - 5, 60), color['bgr'], -1)
                cv2.rectangle(frame, (x1 + 5, 10), (x2 - 5, 60), (255, 255, 255), 3)
            else:
                cv2.rectangle(frame, (x1 + 10, 15), (x2 - 10, 55), color['bgr'], -1)

            # Add color name
            cv2.putText(frame, color['name'][:3], (x1 + 15, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return frame

    def draw_instructions(self, frame):
        """Draw instructions on frame"""
        h = frame.shape[0]
        instructions = [
            "GESTURES:",
            "Index only = Draw",
            "Peace = Color",
            "Open palm = Erase",
            "Two hands supported!"
        ]

        y_start = h - 125
        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (10, y_start + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame


def main():
    """Main function for hand tracking brush"""

    print("="*60)
    print(" "*15 + "HAND TRACKING BRUSH")
    print("="*60)
    print("\n✋ Gestures:")
    print("  👆 Index finger only = Draw")
    print("  ✌️  Peace sign = Change color")
    print("  🖐️  Open palm = Erase mode")
    print("\n✨ Features:")
    print("  Draw with both hands simultaneously")
    print("  Persistent drawing (no deletion when hand not visible)")
    print("\n🎨 Controls:")
    print("  'q' = Quit")
    print("  'c' = Clear canvas (keyboard only)")
    print("  's' = Save drawing")
    print("="*60 + "\n")

    # Initialize brush
    brush = HandBrush()

    # Initialize video capture
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Read first frame to initialize canvas
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        brush.initialize_canvas(frame.shape)

    # Gesture cooldown
    color_change_cooldown = 0

    # Initialize MediaPipe Hands with support for 2 hands
    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    ) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Flip frame horizontally for selfie view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process hand detection
            results = hands.process(rgb_frame)

            # Track which hands are currently visible
            current_hands = set()

            if results.multi_hand_landmarks and results.multi_handedness:
                for idx, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                    # Get hand label (Left or Right)
                    hand_label = handedness.classification[0].label
                    current_hands.add(hand_label)

                    # Draw hand landmarks
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )

                    # Detect gesture
                    current_gesture, position = brush.detect_gesture(hand_landmarks)

                    # Handle gestures
                    if current_gesture == 'draw' and position:
                        # Draw mode - persistent drawing
                        if hand_label in brush.prev_positions:
                            prev_pos = brush.prev_positions[hand_label]
                            if prev_pos is not None:
                                cv2.line(brush.canvas, prev_pos, position, 
                                       brush.current_color, brush.brush_thickness)
                        brush.prev_positions[hand_label] = position
                        brush.erase_mode = False

                        # Draw cursor
                        cv2.circle(frame, position, brush.brush_thickness, brush.current_color, 2)

                    elif current_gesture == 'erase' and position:
                        # Erase mode - persistent erasing
                        if hand_label in brush.prev_positions:
                            prev_pos = brush.prev_positions[hand_label]
                            if prev_pos is not None:
                                cv2.circle(brush.canvas, position, brush.eraser_thickness, (0, 0, 0), -1)
                        brush.prev_positions[hand_label] = position
                        brush.erase_mode = True

                        # Draw eraser cursor
                        cv2.circle(frame, position, brush.eraser_thickness, (255, 255, 255), 2)

                    elif current_gesture == 'color_change' and color_change_cooldown == 0:
                        # Change color
                        brush.change_color()
                        color_change_cooldown = 30  # 30 frames cooldown
                        print(f"Color changed to: {brush.colors[brush.current_color_index]['name']}")
                        brush.prev_positions[hand_label] = None

                    elif current_gesture == 'none':
                        # Reset position for this hand when not drawing
                        brush.prev_positions[hand_label] = None

            # Clean up previous positions for hands that are no longer visible
            # But DON'T delete the canvas - keep drawing persistent
            hands_to_remove = set(brush.prev_positions.keys()) - current_hands
            for hand_label in hands_to_remove:
                brush.prev_positions[hand_label] = None

            # Decrease cooldowns
            if color_change_cooldown > 0:
                color_change_cooldown -= 1

            # Merge canvas with frame
            # Make canvas semi-transparent on camera feed
            alpha = 0.6
            frame = cv2.addWeighted(frame, 1 - alpha, brush.canvas, alpha, 0)

            # Draw UI elements
            frame = brush.draw_color_palette(frame)
            frame = brush.draw_instructions(frame)

            # Display current mode and hands count
            mode_text = f"Mode: {'ERASE' if brush.erase_mode else 'DRAW'}"
            cv2.putText(frame, mode_text, (w - 220, h - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            hands_text = f"Hands: {len(current_hands)}/2"
            cv2.putText(frame, hands_text, (w - 220, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Show frame
            cv2.imshow('Hand Tracking Brush', frame)

            # Also show canvas separately
            cv2.imshow('Canvas', brush.canvas)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                brush.initialize_canvas(frame.shape)
                brush.prev_positions.clear()
                print("Canvas cleared!")
            elif key == ord('s'):
                filename = f"drawing_{np.random.randint(1000, 9999)}.png"
                cv2.imwrite(filename, brush.canvas)
                print(f"Drawing saved as {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Program terminated.")


if __name__ == "__main__":
    main()
