CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20

agent: agent.cpp fow.cpp search.cpp $(wildcard *.hpp)
	$(CXX) $(CXXFLAGS) -o agent agent.cpp fow.cpp search.cpp

clean:
	rm -f agent
