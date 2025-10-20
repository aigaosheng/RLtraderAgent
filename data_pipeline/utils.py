from datetime import datetime
import pytz

def tz_convert(dt: datetime, src_tz = 'US/Eastern', tgt_tz = 'UTC'): #'Asia/Singapore'
    """
    convert dt at source timezone (src_tz) to datetime in target timezone (tgt_tz)
    return: datetime in target timezone
    """
    if dt.tzname() is None:
        #datetime at soruce timezone
        src = pytz.timezone(src_tz)
        dt_local = src.localize(dt)
    else:
        dt_local = dt
    #datetime at target timezone
    target = pytz.timezone(tgt_tz)    
    dt_target = dt_local.astimezone(target)
    # fmt = '%Y-%m-%d %H:%M:%S.000 %z'
    # dt_target2 = dt_target.strftime(fmt)

    return dt_target
