@verified
def literal(buf: Slice[u8]) -> i64:
    result: i64 = 1
    for i in range(len(buf)):
        if buf[i] < 32:
            result = 0
        if buf[i] == 127:
            result = 0
    return result

@verified
def supplementary(buf: Slice[u8]) -> i64:
    result: i64 = 0
    for i in range(len(buf)):
        if buf[i] >= 240:
            result = 1
    return result
