
#include <tice.h>
#include <graphx.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#define N 8

// Training dataset
static const float x[N] = {
    1, 2, 3, 4, 5, 6, 7, 8
};

static const float y[N] = {
    2, 4.1, 5.8, 8.2,
    10.1, 11.8, 14.2, 16
};// Binary classification dataset

static const float classX[N] = {
    -4, -3, -2, -1, 1, 2, 3, 4
};

static const float classY[N] = {
    0, 0, 0, 0, 1, 1, 1, 1
};

bool classificationMode = false;
static bool signalMode = false;
#define SAMPLES 128
#define TRAIN_COUNT 16
#define TEST_COUNT 12
#define PI 3.14159265358979323846f
static float wave[SAMPLES];
static float trainFeatures[TRAIN_COUNT][3];
static float testFeatures[TEST_COUNT][3];
static float weights[3];
static bool featuresReady = false;
static unsigned int testIndex = 0;
static unsigned int confusion[2][2];
static bool showMatrix = false;

// Model parameters
float w = 0;
float b = 0;
float learningRate = 0.02f;

unsigned int epoch = 0;
#define MAX_HISTORY 100

static float lossHistory[MAX_HISTORY];

unsigned int historyCount = 0;

bool lossView = false;
float sigmoid(float z)
{
    if (z > 15.0f)
        z = 15.0f;

    if (z < -15.0f)
        z = -15.0f;

    return 1.0f / (1.0f + expf(-z));
}
// Generate independent synthetic examples, with varied phase, amplitude
// and deterministic high-frequency interference. Labels are frequency bands.
static void makeWave(unsigned int id, bool test)
{
    unsigned int label = id % 2;
    unsigned int j = id / 2;
    float f = test ? (label ? 11.0f + j : 2.5f + 0.6f*j)
                   : (label ? 10.0f + j : 2.0f + 0.7f*j);
    float amp = 0.65f + 0.1f*((j*3 + label + (test?2:0))%7);
    float phase = 0.37f*(j+1) + (test?0.23f:0.0f);
    float noise = 0.10f + 0.025f*(j%4);
    for (int n=0; n<SAMPLES; n++) {
        float t=(float)n/SAMPLES;
        wave[n]=amp*sinf(2*PI*f*t+phase)
               +noise*sinf(2*PI*43*t+phase*2);
    }
}

// Features from the waveform only: normalized spectral band contrast,
// zero crossing rate, and mean squared amplitude. Goertzel evaluates
// selected DFT bins without storing a complete complex spectrum.
static float binPower(int k)
{
    float c=2.0f*cosf(2*PI*k/SAMPLES), a=0, b0=0;
    for(int n=0;n<SAMPLES;n++) {
        float v=wave[n]+c*a-b0; b0=a; a=v;
    }
    float p=a*a+b0*b0-c*a*b0;
    return p>0?p:0;
}
static void extract(float out[3])
{
    float lo=0,hi=0,energy=0;
    int crossings=0;
    for(int k=2;k<=7;k++) lo+=binPower(k);
    for(int k=10;k<=17;k++) hi+=binPower(k);
    for(int n=0;n<SAMPLES;n++) {
        energy+=wave[n]*wave[n];
        if(n && ((wave[n]>=0)!=(wave[n-1]>=0))) crossings++;
    }
    out[0]=(hi-lo)/(hi+lo+0.000001f);
    out[1]=(float)crossings/32.0f-0.5f;
    out[2]=energy/SAMPLES-0.5f;
}
static void prepareFeatures(void)
{
    if(featuresReady) return;
    for(unsigned int i=0;i<TRAIN_COUNT;i++) {
        makeWave(i,false); extract(trainFeatures[i]);
    }
    for(unsigned int i=0;i<TEST_COUNT;i++) {
        makeWave(i,true); extract(testFeatures[i]);
    }
    featuresReady=true;
}
static float signalPredict(const float f[3])
{
    return sigmoid(b+weights[0]*f[0]+weights[1]*f[1]+weights[2]*f[2]);
}
static float signalLoss(void)
{
    float loss=0;
    for(unsigned int i=0;i<TRAIN_COUNT;i++) {
        float p=signalPredict(trainFeatures[i]);
        if(p<0.000001f) p=0.000001f;
        if(p>0.999999f) p=0.999999f;
        loss-=logf(i%2?p:1-p);
    }
    return loss/TRAIN_COUNT;
}
static void trainSignal(void)
{
    float d[3]={0,0,0}, db=0;
    for(unsigned int i=0;i<TRAIN_COUNT;i++) {
        float e=signalPredict(trainFeatures[i])-(float)(i%2);
        for(int k=0;k<3;k++) d[k]+=e*trainFeatures[i][k];
        db+=e;
    }
    for(int k=0;k<3;k++) weights[k]-=learningRate*d[k]/TRAIN_COUNT;
    b-=learningRate*db/TRAIN_COUNT;
}
static void evaluate(void)
{
    for(int a=0;a<2;a++) for(int p=0;p<2;p++) confusion[a][p]=0;
    for(unsigned int i=0;i<TEST_COUNT;i++)
        confusion[i%2][signalPredict(testFeatures[i])>=0.5f]++;
}
// Model prediction
float predict(float input)
{
    float z = w * input + b;

    if (classificationMode)
        return sigmoid(z);

    return z;
}

// Mean squared error
float computeLoss(void)
{
    if (signalMode) return signalLoss();
    float loss = 0;

    for (int i = 0; i < N; i++)
    {
        if (classificationMode)
        {
            float p = predict(classX[i]);

            if (p < 0.000001f)
                p = 0.000001f;

            if (p > 0.999999f)
                p = 0.999999f;

            loss -= classY[i] * logf(p)
                + (1.0f - classY[i])
                * logf(1.0f - p);
        }
        else
        {
            float error = predict(x[i]) - y[i];
            loss += error * error;
        }
    }

    return loss / N;
}

// Gradient descent
void train(void)
{
    if (signalMode) {
        trainSignal();
        epoch++;
        if (historyCount < MAX_HISTORY) lossHistory[historyCount++] = computeLoss();
        return;
    }
    float dw = 0;
    float db = 0;

    for (int i = 0; i < N; i++)
    {
        if (classificationMode)
        {
            float error =
                predict(classX[i]) - classY[i];

            dw += error * classX[i];
            db += error;
        }
        else
        {
            float error = predict(x[i]) - y[i];

            dw += 2.0f * error * x[i];
            db += 2.0f * error;
        }
    }

    dw /= N;
    db /= N;

    w -= learningRate * dw;
    b -= learningRate * db;

    epoch++;

    if (historyCount < MAX_HISTORY)
    {
        lossHistory[historyCount] = computeLoss();
        historyCount++;
    }
}
// Lightweight decimal display
void printFloat(float value)
{
    if (value < 0)
    {
        gfx_PrintChar('-');
        value = -value;
    }

    uint32_t scaled =
        (uint32_t)(value * 10000.0f + 0.5f);

    gfx_PrintUInt(scaled / 10000, 1);
    gfx_PrintChar('.');
    gfx_PrintUInt(scaled % 10000, 4);
}

// Convert model coordinates to pixels
int plotX(float value)
{
    return 25 + value * 31;
}

int plotY(float value)
{
    return 195 - value * 7;
}
void drawLoss(void)
{
    gfx_SetColor(0);

    // Draw axes
    gfx_Line(25, 45, 25, 195);
    gfx_Line(25, 195, 305, 195);

    if (historyCount < 2)
    {
        gfx_PrintStringXY(
            "Train model first", 80, 110);
        return;
    }

    // Find maximum loss for scaling
    float maxLoss = lossHistory[0];

   for (unsigned int i = 1; i < historyCount; i++)
    {
        if (lossHistory[i] > maxLoss)
            maxLoss = lossHistory[i];
    }

    if (maxLoss < 0.000001f)
        maxLoss = 0.000001f;

    // Plot loss history
    gfx_SetColor(31);

for (unsigned int i = 0; i < historyCount - 1; i++)
    {
        gfx_Line(
            25 + 280 * i / (historyCount - 1),
            195 - 140 * lossHistory[i] / maxLoss,

            25 + 280 * (i + 1) / (historyCount - 1),
            195 - 140 * lossHistory[i + 1] / maxLoss
        );
    }

    gfx_PrintStringXY("First 100 epochs max", 85, 198);
}
float computeAccuracy(void)
{
    int correct = 0;

    for (int i = 0; i < N; i++)
    {
        int predictedClass =
            predict(classX[i]) >= 0.5f;

        if (predictedClass == classY[i])
            correct++;
    }

    return 100.0f * correct / N;
}
void drawClassification(void)
{
    gfx_SetColor(0);

    // Draw axes
    gfx_Line(25, 45, 25, 195);
    gfx_Line(25, 195, 305, 195);

    // Classification threshold
    gfx_SetColor(150);
    gfx_Line(25, 120, 305, 120);

    // Plot training data
    for (int i = 0; i < N; i++)
    {
        gfx_SetColor(classY[i] == 0 ? 31 : 224);

        gfx_FillCircle(
            165 + classX[i] * 30,
            190 - classY[i] * 140,
            4
        );
    }

    // Draw sigmoid curve
    gfx_SetColor(0);

    for (int i = 0; i < 280; i++)
    {
        float x1 = (i - 140) / 30.0f;
        float x2 = (i + 1 - 140) / 30.0f;

        gfx_Line(
            25 + i,
            190 - 140 * predict(x1),
            26 + i,
            190 - 140 * predict(x2)
        );
    }

    gfx_SetTextXY(10, 205);
    gfx_PrintString("Accuracy: ");
    printFloat(computeAccuracy());
    gfx_PrintChar('%');
}
// Held-out waveform inspection and confusion matrix (rows actual,
// columns predicted). Test features are never used in gradient descent.
static void drawSignalClassifier(void)
{
    if(showMatrix) {
        evaluate();
        gfx_PrintStringXY("Held-out test: 12 signals",10,48);
        gfx_PrintStringXY("Actual / Predicted",10,68);
        gfx_PrintStringXY("LOW      HIGH",140,88);
        gfx_PrintStringXY("LOW",20,110);
        gfx_PrintStringXY("HIGH",20,135);
        for(int a=0;a<2;a++) for(int p=0;p<2;p++) {
            gfx_SetTextXY(150+p*80,110+a*25);
            gfx_PrintUInt(confusion[a][p],1);
        }
        gfx_SetTextXY(10,165); gfx_PrintString("Test accuracy: ");
        printFloat(100.0f*(confusion[0][0]+confusion[1][1])/TEST_COUNT);
        gfx_PrintChar('%');
    } else {
        makeWave(testIndex,true);
        gfx_SetTextXY(10,48); gfx_PrintString("Test #"); gfx_PrintUInt(testIndex+1,1);
        gfx_PrintString(testIndex%2 ? " Actual: HIGH" : " Actual: LOW");
        gfx_SetColor(0); gfx_Line(15,112,305,112);
        gfx_SetColor(31);
        for(int n=0;n<SAMPLES-1;n++)
            gfx_Line(15+290*n/(SAMPLES-1),112-34*wave[n],
                     15+290*(n+1)/(SAMPLES-1),112-34*wave[n+1]);
        float p=signalPredict(testFeatures[testIndex]);
        gfx_PrintStringXY(p>=0.5f?"Prediction: HIGH":"Prediction: LOW",10,170);
        gfx_SetTextXY(10,184); gfx_PrintString("P(high): "); printFloat(p);
    }
    gfx_PrintStringXY("LEFT/RIGHT: Test  ZOOM: Matrix",10,207);
    gfx_PrintStringXY("ENTER: Train GRAPH: x10",10,220);
    gfx_PrintStringXY("MODE: Switch CLEAR: Exit",10,230);
}

// Draw model and dataset
void render(void)
{
    gfx_FillScreen(255);

    gfx_SetColor(0);

gfx_PrintStringXY(
    signalMode ? "MLCE | Signal Classifier" : classificationMode
        ? "MLCE | Logistic Regression"
        : "MLCE | Linear Regression",
    10, 5);

    gfx_SetTextXY(10, 22);
    gfx_PrintString("Epoch: ");
    gfx_PrintUInt(epoch, 1);

    gfx_SetTextXY(145, 22);
gfx_PrintString(
    (signalMode || classificationMode) ? "BCE: " : "MSE: ");
    printFloat(computeLoss());
    gfx_SetTextXY(10, 34);
gfx_PrintString("Rate: ");
printFloat(learningRate);
if (lossView)
{
    drawLoss();

    gfx_PrintStringXY(
        "TRACE: Model view", 10, 220);

    gfx_PrintStringXY(
        "CLEAR: Exit", 10, 230);

    gfx_SwapDraw();
    return;
}
    if (signalMode) {
        drawSignalClassifier();
        gfx_SwapDraw();
        return;
    }
    if (classificationMode)
    {
        drawClassification();

        gfx_PrintStringXY(
            "ENTER: Train  GRAPH: x10", 10, 220);

        gfx_PrintStringXY(
            "MODE: Switch  CLEAR: Exit", 10, 230);

        gfx_SwapDraw();
        return;
    }
    // Axes
    gfx_Line(25, 45, 25, 195);
    gfx_Line(25, 195, 305, 195);

    // Training data
    gfx_SetColor(31);

    for (int i = 0; i < N; i++)
    {
        gfx_FillCircle(
            plotX(x[i]),
            plotY(y[i]),
            3
        );
    }

    // Regression model
    gfx_SetColor(224);

    for (int i = 0; i < 8; i++)
    {
        gfx_Line(
            plotX(i),
            plotY(predict(i)),
            plotX(i + 1),
            plotY(predict(i + 1))
        );
    }

    // Display parameters
    gfx_SetTextXY(10, 205);
    gfx_PrintString("w: ");
    printFloat(w);

    gfx_SetTextXY(160, 205);
    gfx_PrintString("b: ");
    printFloat(b);

    gfx_PrintStringXY(
        "ENTER: Train  GRAPH: x10", 10, 220);

    gfx_PrintStringXY(
        "DEL: Reset    CLEAR: Exit", 10, 230);

    gfx_SwapDraw();
}

int main(void)
{
    uint8_t key;

    gfx_Begin();
    gfx_SetDrawBuffer();

    render();

    while (1)
    {
        key = os_GetCSC();

        if (key == sk_Clear)
            break;

        switch (key)
        {
            case sk_Enter:
                train();
                break;

            case sk_Graph:
                for (int i = 0; i < 10; i++)
                    train();
                break;
                case sk_Trace:
    lossView = !lossView;
    break;
    case sk_Mode:
    if (signalMode) { signalMode=false; classificationMode=false; }
    else if (classificationMode) {
        classificationMode=false; signalMode=true;
        gfx_FillScreen(255);
        gfx_PrintStringXY("Extracting signal features...",20,110);
        gfx_SwapDraw();
        prepareFeatures();
    } else classificationMode=true;
    for(int k=0;k<3;k++) weights[k]=0;
    showMatrix=false; testIndex=0;

    w = 0;
    b = 0;
    epoch = 0;
    historyCount = 0;
    lossView = false;

    break;
case sk_Zoom:
    if(signalMode) { showMatrix=!showMatrix; lossView=false; }
    break;
case sk_Right:
    if(signalMode) { testIndex=(testIndex+1)%TEST_COUNT; showMatrix=false; lossView=false; }
    break;
case sk_Left:
    if(signalMode) { testIndex=(testIndex+TEST_COUNT-1)%TEST_COUNT; showMatrix=false; lossView=false; }
    break;
case sk_Add:
    if (learningRate < 0.019f)
        learningRate += 0.001f;
    else
        learningRate = 0.020f;
    break;

case sk_Sub:
    if (learningRate > 0.001f)
        learningRate -= 0.001f;
    else
        learningRate = 0.001f;
    break;
            case sk_Del:
    for(int k=0;k<3;k++) weights[k]=0;
    showMatrix=false;
    w = 0;
    b = 0;
    epoch = 0;
    historyCount = 0;
    lossView = false;
    break;

            default:
                continue;
        }

        render();
    }

    gfx_End();

    return 0;
}
