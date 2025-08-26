SHELL := /bin/bash

# Compiler settings
CXX = mpicxx
NVCC = nvcc
CXXFLAGS = -std=c++11 -fopenmp -O3
NVCCFLAGS = -std=c++11 -O3 -arch=sm_35 -Xcompiler -fopenmp
LDFLAGS = -lcudart

# Object files
OBJS = main.o sparse_matrix.o sparse_multiply.o cuda_multiply.o

all: a4

a4: $(OBJS)
	$(CXX) $(CXXFLAGS) -o a4 $(OBJS) $(LDFLAGS)

main.o: main.cpp sparse_matrix.h
	$(CXX) $(CXXFLAGS) -c main.cpp

sparse_matrix.o: sparse_matrix.cpp sparse_matrix.h
	$(CXX) $(CXXFLAGS) -c sparse_matrix.cpp

sparse_multiply.o: sparse_multiply.cpp sparse_matrix.h cuda_multiply.cuh
	$(CXX) $(CXXFLAGS) -c sparse_multiply.cpp

cuda_multiply.o: cuda_multiply.cu cuda_multiply.cuh
	$(NVCC) $(NVCCFLAGS) -c cuda_multiply.cu

clean:
	rm -f *.o a4
