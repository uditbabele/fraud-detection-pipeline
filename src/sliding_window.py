from collections import deque
import time

window = deque()

WINDOW_SIZE = 300   # 5 minutes


def add_transaction(timestamp):

    window.append(timestamp)

    while window and timestamp - window[0] > WINDOW_SIZE:
        window.popleft()

    return len(window)

#count = add_transaction(time.time())
#print("Transactions in last 5 min:", count)
#o(n)instead of o(n2)
#uses
#from sliding_window import add_transaction

#count = add_transaction(time.time())

#print("Transactions in last 5 minutes:", count)