# Uses CXX / CC exported by the Yocto SDK (source ~/jetson-sdk/environment-setup-armv8a-poky-linux)
OPT           ?= -O2
WARN          ?= -Wall -Wextra
STD_CXX       ?= -std=c++20
STD_C         ?= -std=c11
PTHREAD       ?= -pthread
EXTRA_FLAGS   ?=
EXTRA_LDFLAGS ?=

BASE_CXXFLAGS := $(STD_CXX) $(OPT) $(WARN) $(PTHREAD) $(EXTRA_FLAGS)
BASE_CFLAGS   := $(STD_C) $(OPT) $(WARN) $(PTHREAD) $(EXTRA_FLAGS)

CPP_SRCS := $(wildcard *.cpp)
C_SRCS   := $(wildcard *.c)
TARGETS  := $(CPP_SRCS:.cpp=) $(C_SRCS:.c=)

.PHONY: all clean list

all: $(TARGETS)

%: %.cpp
	$(CXX) $(BASE_CXXFLAGS) $< -o $@ $(EXTRA_LDFLAGS)

%: %.c
	$(CC) $(BASE_CFLAGS) $< -o $@ $(EXTRA_LDFLAGS)

list:
	@echo "Targets: $(TARGETS)"

clean:
	rm -f $(TARGETS)
