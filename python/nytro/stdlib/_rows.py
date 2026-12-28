from nytro import MutSlice, Slice, i64, requires, u8, verified


@verified(backend="c")
def reconstruct(row: MutSlice[u8], above: Slice[u8], mode: i64) -> i64:
    requires(len(row) <= 262144)
    requires(len(row) == len(above))
    requires(0 <= mode <= 4)
    if mode == 2:
        for i in range(len(row)):
            row[i] = u8((i64(row[i]) + i64(above[i])) & 255)
    elif mode == 1:
        for i in range(4, len(row)):
            row[i] = u8((i64(row[i]) + i64(row[i - 4])) & 255)
    elif mode >= 3:
        for i in range(len(row)):
            a: i64 = 0
            b: i64 = i64(above[i])
            c: i64 = 0
            if i >= 4:
                a = i64(row[i - 4])
                c = i64(above[i - 4])
            value: i64 = (a + b) >> 1
            if mode == 4:
                pa: i64 = abs(b - c)
                pb: i64 = abs(a - c)
                pc: i64 = abs(a + b - 2 * c)
                if pa <= pb and pa <= pc:
                    value = a
                elif pb <= pc:
                    value = b
                else:
                    value = c
            row[i] = u8((i64(row[i]) + value) & 255)
    return len(row)
