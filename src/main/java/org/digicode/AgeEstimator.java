package org.digicode;

//TIP To <b>Run</b> code, press <shortcut actionId="Run"/> or
// click the <icon src="AllIcons.Actions.Execute"/> icon in the gutter.
import org.opencv.core.*;
import org.opencv.dnn.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;
import org.opencv.highgui.HighGui;

public class AgeEstimator {
    static {
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
    }

    // Labels
    private static final String[] AGE_GROUPS = {
            "(0-2)", "(4-6)", "(8-12)", "(15-20)",
            "(25-32)", "(38-43)", "(48-53)", "(60-100)"
    };
    private static final String[] GENDERS = {"Male", "Female"};

    public static void main(String[] args) {
        // Face detection DNN model
        String faceProto = "C:/Users/FELIX/IdeaProjects/age-estimation/models/deploy.prototxt";
        String faceModel = "C:/Users/FELIX/IdeaProjects/age-estimation/models/res10_300x300_ssd_iter_140000.caffemodel";

        // Age & gender models
        String ageProto = "C:/Users/FELIX/IdeaProjects/age-estimation/models/age_deploy.prototxt";
        String ageModel = "C:/Users/FELIX/IdeaProjects/age-estimation/models/age_net.caffemodel";
        String genderProto = "C:/Users/FELIX/IdeaProjects/age-estimation/models/gender_deploy.prototxt";
        String genderModel = "C:/Users/FELIX/IdeaProjects/age-estimation/models/gender_net.caffemodel";

        Net faceNet = Dnn.readNetFromCaffe(faceProto, faceModel);
        Net ageNet = Dnn.readNetFromCaffe(ageProto, ageModel);
        Net genderNet = Dnn.readNetFromCaffe(genderProto, genderModel);

        VideoCapture cap = new VideoCapture(0);
        if (!cap.isOpened()) {
            System.out.println("❌ Cannot open camera");
            return;
        }

        Mat frame = new Mat();
        while (true) {
            cap.read(frame);
            if (frame.empty()) break;

            // Prepare blob for face detection
            Mat blob = Dnn.blobFromImage(frame, 1.0, new Size(300, 300),
                    new Scalar(104.0, 177.0, 123.0), false, false);

            faceNet.setInput(blob);
            Mat detections = faceNet.forward();

            int cols = frame.cols();
            int rows = frame.rows();
            detections = detections.reshape(1, (int) detections.total() / 7);

            for (int i = 0; i < detections.rows(); i++) {
                double confidence = detections.get(i, 2)[0];
                if (confidence > 0.6) { // Only accept confident detections
                    int x1 = (int) (detections.get(i, 3)[0] * cols);
                    int y1 = (int) (detections.get(i, 4)[0] * rows);
                    int x2 = (int) (detections.get(i, 5)[0] * cols);
                    int y2 = (int) (detections.get(i, 6)[0] * rows);

                    Rect face = new Rect(new Point(x1, y1), new Point(x2, y2));
                    Imgproc.rectangle(frame, face, new Scalar(0, 255, 0), 2);

                    // Extract face ROI
                    Mat faceROI = new Mat(frame, face);

                    // Prepare blob for age & gender nets
                    Mat faceBlob = Dnn.blobFromImage(faceROI, 1.0, new Size(227, 227),
                            new Scalar(78.4263377603, 87.7689143744, 114.895847746), false, false);

                    // Gender prediction
                    genderNet.setInput(faceBlob);
                    Mat genderPreds = genderNet.forward();
                    int genderIdx = getMaxClass(genderPreds);
                    String gender = GENDERS[genderIdx];

                    // Age prediction
                    ageNet.setInput(faceBlob);
                    Mat agePreds = ageNet.forward();
                    int ageIdx = getMaxClass(agePreds);
                    String age = AGE_GROUPS[ageIdx];

                    // Display text
                    Imgproc.putText(frame, gender + ", " + age,
                            new Point(x1, y1 - 10),
                            Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(255, 0, 0), 2);
                }
            }

            HighGui.imshow("Age & Gender Detection (DNN)", frame);
            if (HighGui.waitKey(1) == 27) break; // ESC to exit
        }

        cap.release();
        HighGui.destroyAllWindows();
    }

    private static int getMaxClass(Mat probBlob) {
        Core.MinMaxLocResult mm = Core.minMaxLoc(probBlob.reshape(1,1));
        return (int) mm.maxLoc.x;
    }
}