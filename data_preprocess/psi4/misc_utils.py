import sys


def PrintInfo(Msg=''):
    print(Msg, sep=' ', end='\n', file=sys.stderr)
    sys.stderr.flush()


def PrintWarning(msg):
    PrintInfo("Warning: %s" % msg)


def IsEmpty(Value):
    if Value is None:
        return True

    TextValue = "%s" % Value
    TextValue = TextValue.strip()

    return False if len(TextValue) else True
