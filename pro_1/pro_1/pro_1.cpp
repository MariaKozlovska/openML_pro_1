#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <string>
#include <algorithm>
#include <omp.h>

using namespace std;

using Matrix = vector<vector<double>>;

Matrix createMatrix(int n) {
    return Matrix(n, vector<double>(n, 0.0));
}

void resetMatrix(Matrix& M) {
    int n = (int)M.size();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            M[i][j] = 0.0;
}

void fillManual(Matrix& M, const string& name) {
    int n = (int)M.size();
    cout << "\nВведіть матрицю " << name << ":\n";
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            cout << name << "[" << i << "][" << j << "] = ";
            cin >> M[i][j];
        }
}

bool fillFromFile(Matrix& A, Matrix& B, const string& filename) {
    ifstream fin(filename);
    if (!fin.is_open()) return false;

    int nFile;
    fin >> nFile;

    int n = (int)A.size();
    if (!fin || nFile != n) return false;

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            fin >> A[i][j];

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            fin >> B[i][j];

    fin.close();
    return true;
}

void fillRandom(Matrix& M, int minV, int maxV) {
    int n = (int)M.size();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            M[i][j] = minV + rand() % (maxV - minV + 1);
}

void fillFormula(Matrix& M, int type) {
    int n = (int)M.size();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (type == 1)
                M[i][j] = i + j + 1;
            else
                M[i][j] = (i == j) ? 2.0 : (i - j);
        }
}

void printMatrix(ofstream& file, const Matrix& M, const string& name) {
    int n = (int)M.size();
    file << "\n" << name << ":\n";
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            file << setw(10) << M[i][j];
        file << endl;
    }
}

bool areEqual(const Matrix& A, const Matrix& B, double eps = 1e-9) {
    int n = (int)A.size();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (fabs(A[i][j] - B[i][j]) > eps)
                return false;
    return true;
}

void multiplySequential(const Matrix& A, const Matrix& B, Matrix& C) {
    int n = (int)A.size();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++)
                sum += A[i][k] * B[k][j];
            C[i][j] = sum;
        }
}

void multiplyParallelFor(const Matrix& A, const Matrix& B, Matrix& C, int threads) {
    int n = (int)A.size();
    omp_set_num_threads(threads);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++)
                sum += A[i][k] * B[k][j];
            C[i][j] = sum;
        }
}

void multiplyParallelTask(const Matrix& A, const Matrix& B, Matrix& C, int threads, int blockSize) {
    int n = (int)A.size();
    omp_set_num_threads(threads);

#pragma omp parallel
    {
#pragma omp single
        {
            for (int rowStart = 0; rowStart < n; rowStart += blockSize) {
                int rowEnd = min(rowStart + blockSize, n);

#pragma omp task firstprivate(rowStart, rowEnd) shared(A, B, C, n)
                {
                    for (int i = rowStart; i < rowEnd; i++) {
                        for (int j = 0; j < n; j++) {
                            double sum = 0.0;
                            for (int k = 0; k < n; k++)
                                sum += A[i][k] * B[k][j];
                            C[i][j] = sum;
                        }
                    }
                }
            }

#pragma omp taskwait
        }
    }
}

int main() {

    srand((unsigned)time(0));

    int N;
    cout << "Введіть розмір квадратних матриць N: ";
    cin >> N;

    if (N <= 0) return 1;

    Matrix A = createMatrix(N);
    Matrix B = createMatrix(N);
    Matrix Cseq = createMatrix(N);
    Matrix Cfor = createMatrix(N);
    Matrix Ctask = createMatrix(N);

    cout << "\nСпосіб введення:\n";
    cout << "1 - вручну\n";
    cout << "2 - з файлу\n";
    cout << "3 - випадково\n";
    cout << "4 - формула\n";

    int mode;
    cin >> mode;

    if (mode == 1) {
        fillManual(A, "A");
        fillManual(B, "B");
    }
    else if (mode == 2) {
        string filename;
        cout << "Введіть ім'я файлу: ";
        cin >> filename;
        if (!fillFromFile(A, B, filename)) return 1;
    }
    else if (mode == 3) {
        int minV, maxV;
        cout << "Min = ";
        cin >> minV;
        cout << "Max = ";
        cin >> maxV;
        fillRandom(A, minV, maxV);
        fillRandom(B, minV, maxV);
    }
    else if (mode == 4) {
        fillFormula(A, 1);
        fillFormula(B, 2);
    }
    else return 1;

    ofstream file("result.txt");
    if (!file.is_open()) return 1;

    double start = omp_get_wtime();
    multiplySequential(A, B, Cseq);
    double end = omp_get_wtime();

    double seqTime = end - start;

    cout << "\nSequential time = " << seqTime << endl;

    file << "Matrix multiplication N = " << N << endl;
    file << "Sequential time = " << seqTime << endl;

    int threadsList[] = { 1,2,4,8 };

    cout << "\nParallel for\n";
    cout << "Threads   Time   Speedup   Efficiency   Correct\n";

    for (int t = 0; t < 4; t++) {

        int threads = threadsList[t];
        resetMatrix(Cfor);

        start = omp_get_wtime();
        multiplyParallelFor(A, B, Cfor, threads);
        end = omp_get_wtime();

        double parTime = end - start;
        double speedup = seqTime / parTime;
        double efficiency = speedup / threads;

        cout << threads << "   "
            << parTime << "   "
            << speedup << "   "
            << efficiency << "   "
            << (areEqual(Cseq, Cfor) ? "YES" : "NO") << endl;

        file << "\nThreads = " << threads
            << "\nTime = " << parTime
            << "\nSpeedup = " << speedup
            << "\nEfficiency = " << efficiency << endl;
    }

    cout << "\nTask\n";
    cout << "Threads   Time   Speedup   Efficiency   Correct\n";

    for (int t = 0; t < 4; t++) {

        int threads = threadsList[t];
        resetMatrix(Ctask);

        int blockSize = max(1, N / threads);

        start = omp_get_wtime();
        multiplyParallelTask(A, B, Ctask, threads, blockSize);
        end = omp_get_wtime();

        double parTime = end - start;
        double speedup = seqTime / parTime;
        double efficiency = speedup / threads;

        cout << threads << "   "
            << parTime << "   "
            << speedup << "   "
            << efficiency << "   "
            << (areEqual(Cseq, Ctask) ? "YES" : "NO") << endl;

        file << "\nThreads = " << threads
            << "\nTime = " << parTime
            << "\nSpeedup = " << speedup
            << "\nEfficiency = " << efficiency << endl;
    }

    if (N <= 10) {
        printMatrix(file, A, "Matrix A");
        printMatrix(file, B, "Matrix B");
        printMatrix(file, Cseq, "Result C");
    }

    file.close();

    cout << "\nResults saved to result.txt\n";

    return 0;
}