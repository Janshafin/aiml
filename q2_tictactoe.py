board = [' '] * 9
wins = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]

def winner(b):
    for x, y, z in wins:
        if b[x] == b[y] == b[z] != ' ':
            return b[x]
    return None

def minimax(b, turn):
    w = winner(b)
    if w == 'O': return 1
    if w == 'X': return -1
    if ' ' not in b: return 0
    scores = []
    for i in range(9):
        if b[i] == ' ':
            b[i] = turn
            scores.append(minimax(b, 'X' if turn == 'O' else 'O'))
            b[i] = ' '
    return max(scores) if turn == 'O' else min(scores)

def show(b):
    for i in range(0, 9, 3):
        print(b[i], '|', b[i+1], '|', b[i+2])
    print()

while winner(board) is None and ' ' in board:
    show(board)
    board[int(input("Your move (0-8): "))] = 'X'
    if winner(board) is None and ' ' in board:
        best_score, best_move = -2, None
        for i in range(9):
            if board[i] == ' ':
                board[i] = 'O'
                s = minimax(board, 'X')
                board[i] = ' '
                if s > best_score:
                    best_score, best_move = s, i
        board[best_move] = 'O'
        print("AI plays", best_move)

show(board)
print("Winner:", winner(board) or "Draw")
